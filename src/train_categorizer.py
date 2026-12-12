"""Chart of Accounts (CoA) AI Transaction Categorization training pipeline (PRD Section 4.1).

Generates a reproducible synthetic SMB accounting dataset (outside `data/` so raw
datasets are never modified), splits 60/20/20 stratified with fixed seed 42,
compares classifiers on macro PR-AUC & macro F1, tunes on validation only,
calibrates top-class confidence via IsotonicRegression, evaluates held-out test
ONCE, logs to results/experiments.csv, and saves models/coa_categorizer.joblib.
"""

from __future__ import annotations

import itertools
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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from src.train_banksim import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    log_experiment,
    select_best_f1_threshold,
)

COA_CATEGORIES = [
    "Payroll",
    "Utilities",
    "Vendor Supplies",
    "Travel",
    "Tax",
    "Software & Cloud",
    "Professional Services",
    "Rent & Facilities",
    "Revenue / Sales",
    "Bank Fees",
]

FEATURES = ["text_blob", "is_credit", "is_debit", "log_amount", "is_round_hundred"]

# Spec per category: split-disjoint vendors (train vs val vs test), accounting notes, departments, polarity, amount_range
CATEGORY_SPECS: dict[str, dict] = {
    "Payroll": {
        "train_vendors": ["ADP Payroll Services", "Gusto Payroll", "Paychex Inc", "Rippling HR", "Employee Payroll Run"],
        "val_vendors": ["Justworks HR", "Zenefits Payroll", "BambooHR Benefits"],
        "test_vendors": ["TriNet HR", "Paylocity Corp", "Gusto Benefits"],
        "notes": ["biweekly payroll disbursement", "salaried staff wages", "employee bonus payout", "contractor payroll run", "401k employer match", "direct deposit salary batch", "hourly shift wages"],
        "depts": ["HR", "Operations", "Engineering", "Finance", "General"],
        "polarity": "debit",
        "amt_range": (1200.0, 48000.0),
    },
    "Utilities": {
        "train_vendors": ["Metro Utilities", "PG&E Energy", "ConEdison Power", "AT&T Business Fiber", "Comcast Business"],
        "val_vendors": ["City Water & Sewer", "Republic Waste Services", "Duke Energy"],
        "test_vendors": ["Verizon Telecom", "Pacific Gas & Electric", "Municipal Water Utility"],
        "notes": ["monthly electric utility bill", "fiber internet office connection", "water and sewer service", "commercial natural gas charge", "telecommunications voice line", "municipal waste disposal", "power meter usage"],
        "depts": ["Operations", "Facilities", "Admin", "General"],
        "polarity": "debit",
        "amt_range": (65.0, 3800.0),
    },
    "Vendor Supplies": {
        "train_vendors": ["Staples Business Advantage", "Uline Shipping Supplies", "Office Depot", "Grainger Industrial", "Quill Office Products"],
        "val_vendors": ["McMaster-Carr Supply", "WB Mason Office", "Apex Packaging Supply"],
        "test_vendors": ["Fastenal Supply Co", "Global Industrial Supplies", "Metro Office Paper"],
        "notes": ["printer paper and toner cartridges", "shipping boxes and packing tape", "warehouse packaging materials", "office stationery restock", "janitorial and breakroom supplies", "shop floor parts consumables", "hardware supply order"],
        "depts": ["Operations", "Warehouse", "Admin", "Manufacturing"],
        "polarity": "debit",
        "amt_range": (28.0, 2900.0),
    },
    "Travel": {
        "train_vendors": ["Delta Air Lines", "United Airlines", "Marriott Hotels", "Uber Trip", "Northstar Travel"],
        "val_vendors": ["Southwest Airlines", "Hilton Garden Inn", "Lyft Business"],
        "test_vendors": ["American Airlines", "Hyatt Regency", "Enterprise Rent-A-Car"],
        "notes": ["executive client summit airfare", "hotel lodging onsite audit", "airport ground transportation", "sales conference flight ticket", "rental car regional client visit", "travel meal per diem", "roundtrip airfare booking"],
        "depts": ["Sales", "Executive", "Consulting", "Engineering"],
        "polarity": "debit",
        "amt_range": (24.0, 4600.0),
    },
    "Tax": {
        "train_vendors": ["Internal Revenue Service", "IRS EFTPS", "State Department of Revenue", "Franchise Tax Board"],
        "val_vendors": ["City Tax Collector", "State Tax Commission", "Treasury Tax Deposit"],
        "test_vendors": ["State Comptroller", "Federal Tax EFTPS", "County Tax Assessor"],
        "notes": ["quarterly estimated federal tax", "state corporate franchise tax", "sales tax remittance filing", "employer payroll tax deposit", "municipal property tax", "excise tax settlement", "annual tax filing payment"],
        "depts": ["Finance", "Tax", "Accounting", "General"],
        "polarity": "debit",
        "amt_range": (450.0, 35000.0),
    },
    "Software & Cloud": {
        "train_vendors": ["Amazon Web Services", "CloudHost Inc", "Google Cloud Platform", "Microsoft Azure", "Slack Technologies", "Apex Cloud Licensing"],
        "val_vendors": ["Microsoft 365", "Datadog Inc", "Atlassian Cloud"],
        "test_vendors": ["GitHub Enterprise", "Figma Inc", "Snowflake Computing"],
        "notes": ["monthly compute cluster hosting", "compliance firewall add-on", "enterprise audit platform licensing", "cloud database storage billing", "team collaboration SaaS seat", "observability logs subscription", "annual software license renewal"],
        "depts": ["Engineering", "IT", "Security", "Operations"],
        "polarity": "debit",
        "amt_range": (19.0, 18500.0),
    },
    "Professional Services": {
        "train_vendors": ["Apex Advisory LLC", "Deloitte Audit LLP", "Wilson Sonsini Legal", "KPMG Advisory", "Smith CPA Partners"],
        "val_vendors": ["Grant Thornton LLP", "Cooley Legal Counsel", "BDO Consulting"],
        "test_vendors": ["Vanguard Legal Counsel", "RSM Audit Services", "Baker Tilly Advisory"],
        "notes": ["annual SOX advisory retainer", "external financial audit fee", "corporate legal counsel review", "tax preparation consulting", "compliance readiness assessment", "advisory contract milestone", "fractional CFO consulting"],
        "depts": ["Finance", "Legal", "Executive", "Compliance"],
        "polarity": "debit",
        "amt_range": (650.0, 28000.0),
    },
    "Rent & Facilities": {
        "train_vendors": ["Brookfield Commercial Properties", "CBRE Lease Management", "WeWork Enterprise", "Prologis Warehouse"],
        "val_vendors": ["Regus Office Suites", "JLL Property Management", "Metro Facilities Maintenance"],
        "test_vendors": ["Boston Properties Lease", "Cushman & Wakefield", "Summit Industrial Park"],
        "notes": ["monthly commercial office lease", "warehouse suite base rent", "coworking hub membership", "building CAM property charge", "HVAC preventive maintenance", "office security badge repair"],
        "depts": ["Facilities", "Operations", "Admin", "General"],
        "polarity": "debit",
        "amt_range": (550.0, 24000.0),
    },
    "Revenue / Sales": {
        "train_vendors": ["Stripe Settlement", "Client Retainer Receipt", "Enterprise Customer Wire", "Square Merchant Payout", "Acme Corp Client"],
        "val_vendors": ["Northwind Client Payment", "B2B Subscription Settlement", "Contoso Enterprise Account"],
        "test_vendors": ["Globex Client Remittance", "Initech Retainer Deposit", "Merchant Card Settlement"],
        "notes": ["customer invoice payment received", "monthly SaaS client subscription", "annual platform contract deposit", "Q4 consulting milestone receipt", "merchant card settlement inflow", "product sales order payment", "client ACH remittance"],
        "depts": ["Revenue", "Sales", "Billing", "Finance"],
        "polarity": "credit",
        "amt_range": (150.0, 65000.0),
    },
    "Bank Fees": {
        "train_vendors": ["Chase Commercial Banking", "Mercury Bank Treasury", "Silicon Valley Commercial Bank", "Wells Fargo Treasury"],
        "val_vendors": ["Citibank Wire Desk", "Bank of America Treasury", "PNC Commercial Fee"],
        "test_vendors": ["First Republic Treasury", "US Bank Fee Assessment", "HSBC FX Settlement"],
        "notes": ["outgoing wire transfer fee", "monthly account maintenance charge", "ACH batch processing fee", "foreign exchange conversion spread", "treasury lockbox service charge", "returned item bank fee"],
        "depts": ["Finance", "Treasury", "General"],
        "polarity": "debit",
        "amt_range": (5.0, 240.0),
    },
}


def generate_split_coa_dataset(
    split_name: str,
    n_per_class: int,
    seed: int,
) -> pd.DataFrame:
    """Generate a split with disjoint vendor names and realistic noisy/ambiguous bank memos."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    payment_methods = ["ACH", "Wire", "Corporate Card", "Check", "Direct Debit"]
    vendor_key = f"{split_name}_vendors"
    generic_memos = ["ACH TRANSFER", "CARD PURCHASE", "WIRE SETTLEMENT", "MONTHLY CHARGE", "AUTOPAY"]

    for category, spec in CATEGORY_SPECS.items():
        low_amt, high_amt = spec["amt_range"]
        vendors = spec[vendor_key]
        for _ in range(n_per_class):
            vendor = vendors[int(rng.integers(0, len(vendors)))]
            note = generic_memos[int(rng.integers(0, len(generic_memos)))] if rng.random() < 0.16 else spec["notes"][int(rng.integers(0, len(spec["notes"])))]
            dept = "" if rng.random() < 0.35 else spec["depts"][int(rng.integers(0, len(spec["depts"])))]
            method = payment_methods[int(rng.integers(0, len(payment_methods)))]

            ref = f"INV-{1000 + int(rng.integers(0, 8999))}" if rng.random() < 0.65 else ""
            vendor_fmt = vendor.upper() if rng.random() < 0.25 else (vendor.lower() if rng.random() < 0.15 else vendor)
            if rng.random() < 0.18:
                # Truncate or abbreviate vendor like real bank statement memos
                vendor_fmt = " ".join(vendor_fmt.split()[:2])
            note_part = "" if rng.random() < 0.14 else note

            amt = round(float(np.exp(rng.uniform(np.log(low_amt), np.log(high_amt)))), 2)
            if rng.random() < 0.12:
                amt = float(round(amt / 100.0) * 100.0 or 100.0)

            is_credit = 1 if spec["polarity"] == "credit" else 0
            if rng.random() < 0.04:
                is_credit = 1 - is_credit
            is_debit = 1 - is_credit

            text_blob = " | ".join(p for p in (vendor_fmt, note_part, dept, method, ref) if p).strip()
            rows.append(
                {
                    "split": split_name,
                    "Vendor": vendor_fmt,
                    "Description": note_part,
                    "Department": dept,
                    "Payment_Method": method,
                    "Reference": ref,
                    "Debit": amt if is_debit else 0.0,
                    "Credit": amt if is_credit else 0.0,
                    "Amount": amt,
                    "text_blob": text_blob,
                    "is_credit": is_credit,
                    "is_debit": is_debit,
                    "log_amount": float(np.log1p(amt)),
                    "is_round_hundred": int(amt >= 100 and (round(amt, 2) % 100 == 0)),
                    "Category": category,
                }
            )

    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def compute_multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Compute macro PR-AUC, macro precision, macro recall, and macro F1 (no accuracy)."""
    y_bin = label_binarize(y_true, classes=classes)
    pr_aucs = [
        float(average_precision_score(y_bin[:, idx], proba[:, idx]))
        for idx in range(len(classes))
        if y_bin[:, idx].sum() > 0
    ]
    preds = classes[np.argmax(proba, axis=1)]
    return {
        "pr_auc": float(np.mean(pr_aucs)) if pr_aucs else 0.0,
        "precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
    }


def build_coa_preprocessor(
    feature_cols: list[str],
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 3500,
) -> ColumnTransformer:
    """Build text TF-IDF + numeric scaler transformer for Chart of Accounts inputs."""
    transformers = []
    if "text_blob" in feature_cols:
        transformers.append(
            (
                "text",
                TfidfVectorizer(ngram_range=ngram_range, max_features=max_features, sublinear_tf=True, min_df=2),
                "text_blob",
            )
        )
    num_cols = [c for c in feature_cols if c != "text_blob"]
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    return ColumnTransformer(transformers=transformers)


def run_categorizer_pipeline() -> None:
    train_df = generate_split_coa_dataset("train", n_per_class=220, seed=RANDOM_SEED)
    val_df = generate_split_coa_dataset("val", n_per_class=80, seed=RANDOM_SEED + 1)
    test_df = generate_split_coa_dataset("test", n_per_class=80, seed=RANDOM_SEED + 2)
    df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = RESULTS_DIR / "synthetic_coa_ledger.csv"
    df.to_csv(dataset_path, index=False)

    y_train = train_df["Category"].to_numpy()
    y_val = val_df["Category"].to_numpy()
    y_test = test_df["Category"].to_numpy()
    classes = np.array(sorted(COA_CATEGORIES))

    print(f"=== Chart of Accounts Categorizer Pipeline ({len(df):,} synthetic rows, {len(classes)} classes, vendor-disjoint splits) ===")
    print(f"Disjoint-Vendor Split -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # Step 3: Baseline LogisticRegression
    lr_pipe = Pipeline(
        [
            ("preprocess", build_coa_preprocessor(FEATURES)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    lr_pipe.fit(train_df[FEATURES], y_train)
    lr_val_prob = lr_pipe.predict_proba(val_df[FEATURES])
    lr_val_metrics = compute_multiclass_metrics(y_val, lr_val_prob, lr_pipe.classes_)
    log_experiment("coa_categorizer", "step3_baseline", "LogisticRegression(TF-IDF)", "validation", lr_val_metrics, 0.5, "10 Chart of Accounts classes; synthetic SMB ledger")
    print(f"\n[Step 3] Baseline LR Val -> macro PR-AUC={lr_val_metrics['pr_auc']:.6f}, P={lr_val_metrics['precision']:.6f}, R={lr_val_metrics['recall']:.6f}, F1={lr_val_metrics['f1']:.6f}")

    # Step 4: Model comparison (LR, SGDClassifier-log_loss, RandomForest, LightGBM)
    prep4 = build_coa_preprocessor(FEATURES)
    X_tr4 = prep4.fit_transform(train_df[FEATURES])
    X_va4 = prep4.transform(val_df[FEATURES])

    candidates = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=RANDOM_SEED)),
        ("SGDLogLoss", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("RandomForest", RandomForestClassifier(n_estimators=200, max_depth=24, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=-1)),
        ("LightGBM", lgb.LGBMClassifier(n_estimators=220, learning_rate=0.06, num_leaves=31, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1)),
    ]

    step4_results = []
    print("\n[Step 4] Validation Comparison (Macro Metrics):")
    print(f"{'Model':<20} | {'PR-AUC':>9} | {'Precision':>9} | {'Recall':>9} | {'F1':>9}")
    print("-" * 68)
    for name, est in candidates:
        est.fit(X_tr4, y_train)
        prob_va = est.predict_proba(X_va4)
        metrics = compute_multiclass_metrics(y_val, prob_va, est.classes_)
        step4_results.append((name, est, metrics))
        log_experiment("coa_categorizer", "step4_compare", name, "validation", metrics, 0.5, "10 CoA classes; TF-IDF + numeric polarity")
        print(f"{name:<20} | {metrics['pr_auc']:>9.6f} | {metrics['precision']:>9.6f} | {metrics['recall']:>9.6f} | {metrics['f1']:>9.6f}")

    step4_results.sort(key=lambda r: r[2]["pr_auc"], reverse=True)
    top_two_names = [step4_results[0][0], step4_results[1][0]]

    # Step 5: Validation-only hyperparameter tuning over TF-IDF n-grams & top-2 classifiers
    best_cfg = None
    best_pipe = None
    best_val_pr = -1.0

    for ngram in [(1, 1), (1, 2)]:
        for max_f in [2000, 4500]:
            for name in top_two_names:
                if name == "LogisticRegression":
                    for c_val in [0.5, 1.5, 4.0]:
                        pipe = Pipeline(
                            [
                                ("preprocess", build_coa_preprocessor(FEATURES, ngram_range=ngram, max_features=max_f)),
                                ("clf", LogisticRegression(max_iter=1000, C=c_val, class_weight="balanced", random_state=RANDOM_SEED)),
                            ]
                        )
                        pipe.fit(train_df[FEATURES], y_train)
                        m = compute_multiclass_metrics(y_val, pipe.predict_proba(val_df[FEATURES]), pipe.classes_)
                        if m["pr_auc"] > best_val_pr:
                            best_val_pr = m["pr_auc"]
                            best_pipe = pipe
                            best_cfg = {"model": name, "ngram_range": ngram, "max_features": max_f, "C": c_val}
                elif name == "SGDLogLoss":
                    for alpha in [1e-5, 5e-5, 2e-4]:
                        pipe = Pipeline(
                            [
                                ("preprocess", build_coa_preprocessor(FEATURES, ngram_range=ngram, max_features=max_f)),
                                ("clf", SGDClassifier(loss="log_loss", alpha=alpha, max_iter=1200, class_weight="balanced", random_state=RANDOM_SEED)),
                            ]
                        )
                        pipe.fit(train_df[FEATURES], y_train)
                        m = compute_multiclass_metrics(y_val, pipe.predict_proba(val_df[FEATURES]), pipe.classes_)
                        if m["pr_auc"] > best_val_pr:
                            best_val_pr = m["pr_auc"]
                            best_pipe = pipe
                            best_cfg = {"model": name, "ngram_range": ngram, "max_features": max_f, "alpha": alpha}
                elif name == "LightGBM":
                    for lr in [0.04, 0.08]:
                        pipe = Pipeline(
                            [
                                ("preprocess", build_coa_preprocessor(FEATURES, ngram_range=ngram, max_features=max_f)),
                                ("clf", lgb.LGBMClassifier(n_estimators=260, learning_rate=lr, num_leaves=31, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1)),
                            ]
                        )
                        pipe.fit(train_df[FEATURES], y_train)
                        m = compute_multiclass_metrics(y_val, pipe.predict_proba(val_df[FEATURES]), pipe.classes_)
                        if m["pr_auc"] > best_val_pr:
                            best_val_pr = m["pr_auc"]
                            best_pipe = pipe
                            best_cfg = {"model": name, "ngram_range": ngram, "max_features": max_f, "learning_rate": lr}

    assert best_pipe is not None and best_cfg is not None
    val_probs = best_pipe.predict_proba(val_df[FEATURES])
    val_metrics_raw = compute_multiclass_metrics(y_val, val_probs, best_pipe.classes_)
    log_experiment("coa_categorizer", "step5_tuned", f"{best_cfg['model']}(tuned)", "validation", val_metrics_raw, 0.5, json.dumps(best_cfg))
    print(f"\n[Step 5] Best Val Config: {best_cfg} -> macro PR-AUC={val_metrics_raw['pr_auc']:.6f}, F1={val_metrics_raw['f1']:.6f}")

    # Step 6: Feature ablation (text-only vs polarity+amount-only vs full)
    print("\n[Step 6] Feature Group Ablation (Validation):")
    for grp_name, sub_cols in [
        ("drop_text_blob (polarity+amount only)", [c for c in FEATURES if c != "text_blob"]),
        ("drop_polarity_and_amount (text_blob only)", ["text_blob"]),
    ]:
        ab_pipe = Pipeline(
            [
                ("preprocess", build_coa_preprocessor(sub_cols, ngram_range=best_cfg["ngram_range"], max_features=best_cfg["max_features"])),
                ("clf", clone(best_pipe.named_steps["clf"])),
            ]
        )
        ab_pipe.fit(train_df[sub_cols], y_train)
        ab_m = compute_multiclass_metrics(y_val, ab_pipe.predict_proba(val_df[sub_cols]), ab_pipe.classes_)
        print(f"  - {grp_name:<42}: Val PR-AUC={ab_m['pr_auc']:.6f} ({ab_m['pr_auc'] - val_metrics_raw['pr_auc']:+.6f}), F1={ab_m['f1']:.6f}")

    # Step 7: Calibrate top-1 prediction confidence via IsotonicRegression on validation, pick confidence threshold, test ONCE
    val_top1_raw = np.max(val_probs, axis=1)
    val_top1_correct = (best_pipe.classes_[np.argmax(val_probs, axis=1)] == y_val).astype(int)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_top1_raw, val_top1_correct)
    val_cal_conf = calibrator.predict(val_top1_raw)
    conf_threshold = select_best_f1_threshold(val_top1_correct, val_cal_conf)

    test_probs = best_pipe.predict_proba(test_df[FEATURES])
    test_metrics = compute_multiclass_metrics(y_test, test_probs, best_pipe.classes_)
    test_top1_cal = calibrator.predict(np.max(test_probs, axis=1))
    test_high_conf_pct = round(float((test_top1_cal >= conf_threshold).mean() * 100.0), 2)

    log_experiment("coa_categorizer", "step7_final_val", f"{best_cfg['model']}+Isotonic", "validation", val_metrics_raw, conf_threshold, "calibrated top-1 confidence on validation")
    log_experiment("coa_categorizer", "step7_final_test", f"{best_cfg['model']}+Isotonic", "test", test_metrics, conf_threshold, f"evaluated test once; {test_high_conf_pct}% high-confidence")

    bundle_path = MODELS_DIR / "coa_categorizer.joblib"
    joblib.dump(
        {
            "model": best_pipe,
            "calibrator": calibrator,
            "threshold": float(conf_threshold),
            "features": list(FEATURES),
        },
        bundle_path,
    )

    card_path = RESULTS_DIR / "model_card_coa_categorizer.md"
    card_path.write_text(
        "\n".join(
            [
                "# Model Card: Chart of Accounts Transaction Categorizer",
                "",
                "## Overview",
                f"- **Dataset:** Synthetic SMB General Ledger (`{dataset_path.relative_to(ROOT).as_posix()}`, {len(df):,} rows across {len(classes)} Chart of Accounts classes)",
                f"- **Winning Model:** `{best_cfg['model']}` (`TF-IDF` + numeric polarity/amount) + `IsotonicRegression` confidence calibrator",
                f"- **Random Seed:** `{RANDOM_SEED}`",
                "- **Bundle Path:** `models/coa_categorizer.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
                f"- **Confidence Review Threshold (Validation F1-optimal):** `{conf_threshold:.6f}`",
                "",
                "## Categories (10)",
                ", ".join(f"`{c}`" for c in classes),
                "",
                f"## Features ({len(FEATURES)})",
                ", ".join(f"`{f}`" for f in FEATURES),
                "",
                "## Evaluation Metrics (Macro Average)",
                "",
                "| Split | PR-AUC | Precision | Recall | F1 | Threshold |",
                "|---|---|---|---|---|---|",
                f"| Validation | {val_metrics_raw['pr_auc']:.6f} | {val_metrics_raw['precision']:.6f} | {val_metrics_raw['recall']:.6f} | {val_metrics_raw['f1']:.6f} | {conf_threshold:.4f} |",
                f"| Test (evaluated once) | {test_metrics['pr_auc']:.6f} | {test_metrics['precision']:.6f} | {test_metrics['recall']:.6f} | {test_metrics['f1']:.6f} | {conf_threshold:.4f} |",
                "",
                "## Limitations",
                "- Trained on synthetic SMB bookkeeping descriptions because none of the public fraud/audit datasets (`BankSim`, `PaySim`, `UCI Audit`, `IEEE-CIS`) includes Chart of Accounts category labels.",
                "- Real customer ERP/bank descriptions with custom vendor names may require fine-tuning or human review on low-confidence predictions.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"\n[Step 7] Final CoA Categorizer ({best_cfg['model']} + Isotonic) | conf_threshold={conf_threshold:.6f}")
    print(f"  Val  -> Macro PR-AUC={val_metrics_raw['pr_auc']:.6f}, P={val_metrics_raw['precision']:.6f}, R={val_metrics_raw['recall']:.6f}, F1={val_metrics_raw['f1']:.6f}")
    print(f"  Test -> Macro PR-AUC={test_metrics['pr_auc']:.6f}, P={test_metrics['precision']:.6f}, R={test_metrics['recall']:.6f}, F1={test_metrics['f1']:.6f} ({test_high_conf_pct}% >= conf threshold)")
    print(f"Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run_categorizer_pipeline()
