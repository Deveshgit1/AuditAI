"""Real-World Vendor Checkbook Chart of Accounts Classification Pipeline (`AGENTS.md` compliant).

Trains on `external_data/delaware_checkbook/delaware_fy25_60k.csv` (60,000 real vendor
disbursements spanning 2024-07-04..2024-07-22):
- Maps raw state expenditure categories cleanly into 6 standard SMB-aligned Chart of Accounts buckets.
- Strictly splits chronologically by `check_date` (60% train / 20% val / 20% test).
- Drops `check_number`, `fiscal_year`, `fiscal_period`, and raw `category` from features.
- Evaluates macro PR-AUC, precision, recall, F1 (no accuracy), tunes on validation only,
  calibrates confidence via IsotonicRegression on validation, evaluates test ONCE, and saves
  `models/delaware_coa.joblib` + `results/model_card_delaware_coa.md`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train_banksim import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    log_experiment,
    select_best_f1_threshold,
)
from src.train_categorizer import compute_multiclass_metrics

DATA_PATH = ROOT / "external_data" / "delaware_checkbook" / "delaware_fy25_60k.csv"

CATEGORY_MAP: dict[str, str] = {
    # Payroll & Benefits
    "EMPLOYEE UNION DUES": "Payroll & Benefits",
    "WORKMEN'S COMPENSATION": "Payroll & Benefits",
    "EMPLOYER'S SHARE-MEDICARE": "Payroll & Benefits",
    "UNEMPLOYMENT INS BENEFITS": "Payroll & Benefits",
    "EMPLYR SH/SOCIAL SECURITY": "Payroll & Benefits",
    "PENSIONS/EMPLOYER'S SHARE": "Payroll & Benefits",
    "HEALTH INS/EMPLOYERS' SH": "Payroll & Benefits",
    "TEMPORARY EMPLOYMENT SERVICE": "Payroll & Benefits",
    "SALARIES/WAGES-EMPLOYEES": "Payroll & Benefits",
    "EMPLOYEE GARNISHMENTS": "Payroll & Benefits",
    "EMPLOYEE CHARITABLE CONTRIB": "Payroll & Benefits",
    "EMPLOYEE OTHER MISC DEDUCTIONS": "Payroll & Benefits",
    "TEACHERS": "Payroll & Benefits",
    # Utilities
    "ELECTRIC": "Utilities",
    "TELECOMMUNICATION": "Utilities",
    "PUBLIC UTILITIES": "Utilities",
    "NATURAL GAS": "Utilities",
    "ENERGY": "Utilities",
    # Vendor Supplies
    "INSTRUCTIONAL SUPPLIES": "Vendor Supplies",
    "OFFICE SUPPLIES": "Vendor Supplies",
    "OPERATING SUPPLIES": "Vendor Supplies",
    "CUSTODIAL SUPPLIES": "Vendor Supplies",
    "FOOD": "Vendor Supplies",
    "FOOD SERVICE": "Vendor Supplies",
    "BUILDING MATERIALS": "Vendor Supplies",
    # Professional Services
    "MEDICAL SERVICES": "Professional Services",
    "OTHER PROFESSIONAL SERVICE": "Professional Services",
    "CONSULTANTS": "Professional Services",
    "LEGAL SERVICES": "Professional Services",
    "RELATED SERVICES": "Professional Services",
    # Rent & Facilities
    "EQUIPMENT RENTAL": "Rent & Facilities",
    "FLEET RENTAL": "Rent & Facilities",
    "MAINTENANCE": "Rent & Facilities",
    "BUILDING/GROUNDS REPAIR": "Rent & Facilities",
    "EQUIPMENT SUPP & MAINT MAT": "Rent & Facilities",
    # Travel & Transportation
    "MEALS - OUT-OF-STATE": "Travel",
    "TRANSPORTATION SERVICES": "Travel",
}

FEATURES = ["text_blob", "log_amount", "is_round_hundred", "day_of_week"]


def load_and_prepare_delaware(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df["coa_target"] = df["category"].astype("string").str.strip().map(CATEGORY_MAP)
    df = df[df["coa_target"].notna()].copy()

    df["check_date"] = pd.to_datetime(df["check_date"], errors="coerce")
    df = df.dropna(subset=["check_date"]).sort_values("check_date", kind="mergesort").reset_index(drop=True)

    vendor = df["vendor"].astype("string").fillna("").str.strip()
    dept = df["department"].astype("string").fillna("").str.strip()
    div = df["division"].astype("string").fillna("").str.strip()
    fund = df["fund_type"].astype("string").fillna("").str.strip()
    df["text_blob"] = (vendor + " | " + dept + " | " + div + " | " + fund).str.strip()

    amt = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).abs()
    df["log_amount"] = np.log1p(amt)
    df["is_round_hundred"] = ((amt >= 100.0) & ((amt.round(2) % 100.0) == 0.0)).astype(int)
    df["day_of_week"] = df["check_date"].dt.day_of_week.astype(int)
    return df


def build_delaware_preprocessor(
    feature_cols: list[str],
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 8000,
) -> ColumnTransformer:
    transformers = []
    if "text_blob" in feature_cols:
        transformers.append(
            ("text", TfidfVectorizer(ngram_range=ngram_range, max_features=max_features, sublinear_tf=True, min_df=2), "text_blob")
        )
    num_cols = [c for c in feature_cols if c != "text_blob"]
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    return ColumnTransformer(transformers=transformers)


def run_delaware_pipeline() -> None:
    df = load_and_prepare_delaware()
    q60 = df["check_date"].quantile(0.60)
    q80 = df["check_date"].quantile(0.80)

    train_df = df[df["check_date"] <= q60].reset_index(drop=True)
    val_df = df[(df["check_date"] > q60) & (df["check_date"] <= q80)].reset_index(drop=True)
    test_df = df[df["check_date"] > q80].reset_index(drop=True)

    y_train = train_df["coa_target"].to_numpy()
    y_val = val_df["coa_target"].to_numpy()
    y_test = test_df["coa_target"].to_numpy()
    classes = np.array(sorted(df["coa_target"].unique()))

    print(f"=== Delaware Real Vendor Disbursement CoA Pipeline ({len(df):,} rows, {len(classes)} mapped CoA classes) ===")
    print(f"Time Split on check_date -> Train <= {q60.date()}: {len(train_df):,} | Val ..{q80.date()}: {len(val_df):,} | Test: {len(test_df):,}")

    # Step 3: Baseline LogisticRegression
    lr_pipe = Pipeline(
        [
            ("preprocess", build_delaware_preprocessor(FEATURES)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    lr_pipe.fit(train_df[FEATURES], y_train)
    lr_m = compute_multiclass_metrics(y_val, lr_pipe.predict_proba(val_df[FEATURES]), lr_pipe.classes_)
    log_experiment("delaware_coa", "step3_baseline", "LogisticRegression(TF-IDF)", "validation", lr_m, 0.5, f"{len(classes)} CoA buckets; check_date time split")
    print(f"\n[Step 3] Baseline LR Val -> Macro PR-AUC={lr_m['pr_auc']:.6f}, P={lr_m['precision']:.6f}, R={lr_m['recall']:.6f}, F1={lr_m['f1']:.6f}")

    # Step 4: Model comparison
    prep4 = build_delaware_preprocessor(FEATURES)
    X_tr4 = prep4.fit_transform(train_df[FEATURES])
    X_va4 = prep4.transform(val_df[FEATURES])

    models = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=RANDOM_SEED)),
        ("SGDLogLoss", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("RandomForest", RandomForestClassifier(n_estimators=200, max_depth=28, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=-1)),
        ("LightGBM", lgb.LGBMClassifier(n_estimators=220, learning_rate=0.06, num_leaves=45, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1)),
    ]

    step4_res = []
    print("\n[Step 4] Validation Comparison (Macro Metrics):")
    print(f"{'Model':<20} | {'PR-AUC':>9} | {'Precision':>9} | {'Recall':>9} | {'F1':>9}")
    print("-" * 68)
    for name, est in models:
        est.fit(X_tr4, y_train)
        m = compute_multiclass_metrics(y_val, est.predict_proba(X_va4), est.classes_)
        step4_res.append((name, est, m))
        log_experiment("delaware_coa", "step4_compare", name, "validation", m, 0.5, "real vendor disbursements")
        print(f"{name:<20} | {m['pr_auc']:>9.6f} | {m['precision']:>9.6f} | {m['recall']:>9.6f} | {m['f1']:>9.6f}")

    step4_res.sort(key=lambda r: r[2]["pr_auc"], reverse=True)
    top_two = [step4_res[0][0], step4_res[1][0]]

    # Step 5: Validation tuning over top 2 models
    best_pipe = None
    best_cfg = None
    best_pr = -1.0
    for ngram in [(1, 1), (1, 2)]:
        for max_f in [5000, 12000]:
            for mname in top_two:
                if mname == "LogisticRegression":
                    for c_val in [0.5, 2.0, 5.0]:
                        p = Pipeline([("preprocess", build_delaware_preprocessor(FEATURES, ngram, max_f)), ("clf", LogisticRegression(max_iter=1000, C=c_val, class_weight="balanced", random_state=RANDOM_SEED))])
                        p.fit(train_df[FEATURES], y_train)
                        m = compute_multiclass_metrics(y_val, p.predict_proba(val_df[FEATURES]), p.classes_)
                        if m["pr_auc"] > best_pr:
                            best_pr, best_pipe, best_cfg = m["pr_auc"], p, {"model": mname, "ngram_range": ngram, "max_features": max_f, "C": c_val}
                elif mname == "SGDLogLoss":
                    for alpha in [1e-5, 5e-5, 2e-4]:
                        p = Pipeline([("preprocess", build_delaware_preprocessor(FEATURES, ngram, max_f)), ("clf", SGDClassifier(loss="log_loss", alpha=alpha, max_iter=1200, class_weight="balanced", random_state=RANDOM_SEED))])
                        p.fit(train_df[FEATURES], y_train)
                        m = compute_multiclass_metrics(y_val, p.predict_proba(val_df[FEATURES]), p.classes_)
                        if m["pr_auc"] > best_pr:
                            best_pr, best_pipe, best_cfg = m["pr_auc"], p, {"model": mname, "ngram_range": ngram, "max_features": max_f, "alpha": alpha}
                elif mname == "LightGBM":
                    for lr in [0.05, 0.1]:
                        p = Pipeline([("preprocess", build_delaware_preprocessor(FEATURES, ngram, max_f)), ("clf", lgb.LGBMClassifier(n_estimators=260, learning_rate=lr, num_leaves=45, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1))])
                        p.fit(train_df[FEATURES], y_train)
                        m = compute_multiclass_metrics(y_val, p.predict_proba(val_df[FEATURES]), p.classes_)
                        if m["pr_auc"] > best_pr:
                            best_pr, best_pipe, best_cfg = m["pr_auc"], p, {"model": mname, "ngram_range": ngram, "max_features": max_f, "learning_rate": lr}
                elif mname == "RandomForest":
                    p = Pipeline([("preprocess", build_delaware_preprocessor(FEATURES, ngram, max_f)), ("clf", RandomForestClassifier(n_estimators=240, max_depth=32, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=-1))])
                    p.fit(train_df[FEATURES], y_train)
                    m = compute_multiclass_metrics(y_val, p.predict_proba(val_df[FEATURES]), p.classes_)
                    if m["pr_auc"] > best_pr:
                        best_pr, best_pipe, best_cfg = m["pr_auc"], p, {"model": mname, "ngram_range": ngram, "max_features": max_f}

    assert best_pipe is not None and best_cfg is not None
    val_probs = best_pipe.predict_proba(val_df[FEATURES])
    val_m = compute_multiclass_metrics(y_val, val_probs, best_pipe.classes_)
    log_experiment("delaware_coa", "step5_tuned", f"{best_cfg['model']}(tuned)", "validation", val_m, 0.5, json.dumps(best_cfg))
    print(f"\n[Step 5] Best Val Config: {best_cfg} -> Macro PR-AUC={val_m['pr_auc']:.6f}, F1={val_m['f1']:.6f}")

    # Step 6: Skeptical ablation check
    print("\n[Step 6] Skeptical Feature Ablation (Validation):")
    for lbl, sub_cols in [
        ("drop_text_blob (amount/dow only)", [c for c in FEATURES if c != "text_blob"]),
        ("drop_numeric (text_blob only)", ["text_blob"]),
    ]:
        ap = Pipeline([("preprocess", build_delaware_preprocessor(sub_cols, best_cfg["ngram_range"], best_cfg["max_features"])), ("clf", clone(best_pipe.named_steps["clf"]))])
        ap.fit(train_df[sub_cols], y_train)
        am = compute_multiclass_metrics(y_val, ap.predict_proba(val_df[sub_cols]), ap.classes_)
        print(f"  - {lbl:<35}: Val PR-AUC={am['pr_auc']:.6f} ({am['pr_auc'] - val_m['pr_auc']:+.6f}), F1={am['f1']:.6f}")

    # Step 7: Calibrate top-1 confidence on validation, pick confidence threshold, test ONCE
    val_top1_raw = np.max(val_probs, axis=1)
    val_top1_ok = (best_pipe.classes_[np.argmax(val_probs, axis=1)] == y_val).astype(int)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_top1_raw, val_top1_ok)
    threshold = select_best_f1_threshold(val_top1_ok, calibrator.predict(val_top1_raw))

    test_probs = best_pipe.predict_proba(test_df[FEATURES])
    test_m = compute_multiclass_metrics(y_test, test_probs, best_pipe.classes_)
    test_high_conf = round(float((calibrator.predict(np.max(test_probs, axis=1)) >= threshold).mean() * 100.0), 2)

    log_experiment("delaware_coa", "step7_final_val", f"{best_cfg['model']}+Isotonic", "validation", val_m, threshold, "calibrated top-1 confidence on validation")
    log_experiment("delaware_coa", "step7_final_test", f"{best_cfg['model']}+Isotonic", "test", test_m, threshold, f"evaluated test once; {test_high_conf}% >= conf threshold")

    bundle_path = MODELS_DIR / "delaware_coa.joblib"
    joblib.dump(
        {"model": best_pipe, "calibrator": calibrator, "threshold": float(threshold), "features": list(FEATURES)},
        bundle_path,
    )

    card_path = RESULTS_DIR / "model_card_delaware_coa.md"
    card_path.write_text(
        "\n".join(
            [
                "# Model Card: Delaware Checkbook Real-Vendor CoA Classifier",
                "",
                "## Overview",
                f"- **Dataset:** `external_data/delaware_checkbook/delaware_fy25_60k.csv` ({len(df):,} real vendor disbursement rows mapped into {len(classes)} Chart of Accounts categories)",
                f"- **Winning Model:** `{best_cfg['model']}` (`TF-IDF` + numeric features) + `IsotonicRegression` confidence calibrator",
                f"- **Random Seed:** `{RANDOM_SEED}`",
                "- **Bundle Path:** `models/delaware_coa.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
                f"- **Confidence Threshold (Validation F1-optimal):** `{threshold:.6f}`",
                "",
                "## Split & Leakage Controls",
                f"- **Chronological Time Split on `check_date`:** Train `<= {q60.date()}` ({len(train_df):,}), Val `.. {q80.date()}` ({len(val_df):,}), Test `> {q80.date()}` ({len(test_df):,}).",
                "- **Excluded Leakage Columns:** `check_number`, `fiscal_year`, `fiscal_period`, raw `category`.",
                "",
                "## Categories (6)",
                ", ".join(f"`{c}`" for c in classes),
                "",
                "## Evaluation Metrics (Macro Average)",
                "",
                "| Split | PR-AUC | Precision | Recall | F1 | Threshold |",
                "|---|---|---|---|---|---|",
                f"| Validation | {val_m['pr_auc']:.6f} | {val_m['precision']:.6f} | {val_m['recall']:.6f} | {val_m['f1']:.6f} | {threshold:.4f} |",
                f"| Test (evaluated once) | {test_m['pr_auc']:.6f} | {test_m['precision']:.6f} | {test_m['recall']:.6f} | {test_m['f1']:.6f} | {threshold:.4f} |",
                "",
                "## Limitations",
                "- Real public sector disbursement checkbook (State of Delaware FY25); includes public-sector vendor patterns (utilities, supplies, payroll benefits, facilities, travel, professional services) rather than private B2B SaaS revenue.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"\n[Step 7] Final Delaware CoA ({best_cfg['model']} + Isotonic) | conf_threshold={threshold:.6f}")
    print(f"  Val  -> Macro PR-AUC={val_m['pr_auc']:.6f}, P={val_m['precision']:.6f}, R={val_m['recall']:.6f}, F1={val_m['f1']:.6f}")
    print(f"  Test -> Macro PR-AUC={test_m['pr_auc']:.6f}, P={test_m['precision']:.6f}, R={test_m['recall']:.6f}, F1={test_m['f1']:.6f} ({test_high_conf}% >= conf threshold)")
    print(f"Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run_delaware_pipeline()
