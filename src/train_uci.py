"""UCI Audit Data training pipeline (Step 9, Order 2: Steps 3-7).

Small dataset (776 rows, no time column):
- Drops Audit_Risk (AGENTS.md) and constant Detection_Risk.
- Uses an 80/20 stratified train/test split; inside the 80% training data uses
  5-fold StratifiedKFold CV for baseline, model comparison, light Optuna tuning,
  and Step 6 leakage investigation (catching composite formula leakage and
  evaluating raw-only audit inputs).
- Calibrates with IsotonicRegression on OOF validation probabilities, selects threshold
  on validation OOF, evaluates held-out test ONCE, and saves models/uci_audit.joblib.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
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

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PATH = ROOT / "data" / "UCI Audit Data Database" / "audit_data" / "audit_risk.csv"
TARGET_COL = "Risk"

# Composite score/risk formula columns that deterministically reconstruct Audit_Risk / Risk
COMPOSITE_LEAKAGE_COLS = [
    "Score_A",
    "Risk_A",
    "Score_B",
    "Risk_B",
    "TOTAL",
    "Score_B.1",
    "Risk_C",
    "Score_MV",
    "Risk_D",
    "RiSk_E",
    "Prob",
    "Risk_F",
    "Score",
    "Inherent_Risk",
    "CONTROL_RISK",
]

RAW_NUMERIC_FEATURES = [
    "Sector_score",
    "LOCATION_ID_num",
    "PARA_A",
    "PARA_B",
    "numbers",
    "Money_Value",
    "District_Loss",
    "PROB",
    "History",
]
RAW_CATEGORICAL_FEATURES = ["LOCATION_ID_str"]
RAW_FEATURES = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

NON_AUDIT_RISK_NUMERIC = RAW_NUMERIC_FEATURES + COMPOSITE_LEAKAGE_COLS
NON_AUDIT_RISK_FEATURES = NON_AUDIT_RISK_NUMERIC + RAW_CATEGORICAL_FEATURES


def load_and_prepare_uci(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load audit_risk.csv read-only, drop Audit_Risk & Detection_Risk, and parse LOCATION_ID."""
    df = pd.read_csv(csv_path).copy()
    df["LOCATION_ID_str"] = df["LOCATION_ID"].astype(str).str.strip()
    df["LOCATION_ID_num"] = pd.to_numeric(df["LOCATION_ID_str"], errors="coerce")
    df["log_Money_Value"] = np.log1p(np.clip(pd.to_numeric(df["Money_Value"], errors="coerce").fillna(0.0), 0.0, None))
    df["para_sum"] = pd.to_numeric(df["PARA_A"], errors="coerce").fillna(0.0) + pd.to_numeric(df["PARA_B"], errors="coerce").fillna(0.0)
    # Never keep Audit_Risk or constant Detection_Risk
    return df.drop(columns=["Audit_Risk", "Detection_Risk"], errors="ignore")


def split_uci_stratified(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 stratified split (no time column)."""
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df[TARGET_COL],
        random_state=RANDOM_SEED,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_uci_preprocessor(feature_cols: list[str], scale_numeric: bool = False) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if c != "LOCATION_ID_str"]
    cat_cols = [c for c in feature_cols if c == "LOCATION_ID_str"]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers)


def _cv_oof_probs(estimator_fn, X_df: pd.DataFrame, y: np.ndarray, feature_cols: list[str], scale_numeric: bool = False) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in cv.split(X_df, y):
        prep = build_uci_preprocessor(feature_cols, scale_numeric=scale_numeric)
        X_tr = prep.fit_transform(X_df.iloc[tr_idx][feature_cols])
        X_va = prep.transform(X_df.iloc[va_idx][feature_cols])
        model = estimator_fn()
        model.fit(X_tr, y[tr_idx])
        oof[va_idx] = model.predict_proba(X_va)[:, 1]
    return oof


def run_uci_pipeline() -> None:
    df = load_and_prepare_uci()
    train_df, test_df = split_uci_stratified(df)
    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    assert "Audit_Risk" not in NON_AUDIT_RISK_FEATURES
    assert TARGET_COL not in NON_AUDIT_RISK_FEATURES

    print(f"=== UCI Audit Data Pipeline (n_train_cv={len(train_df)}, n_test={len(test_df)}) ===")

    # Step 3: Baseline Logistic Regression (5-fold stratified CV on raw non-formula features)
    lr_oof = _cv_oof_probs(
        lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED),
        train_df,
        y_train,
        RAW_FEATURES,
        scale_numeric=True,
    )
    lr_metrics = compute_metrics(y_train, lr_oof, threshold=0.5)
    log_experiment("uci_audit", "step3_baseline", "LogisticRegression(balanced)", "cv5_train", lr_metrics, 0.5, "10 raw features; Audit_Risk dropped")
    print(f"\n[Step 3] Baseline LR (5-fold CV, raw features) -> PR-AUC={lr_metrics['pr_auc']:.6f}, P={lr_metrics['precision']:.6f}, R={lr_metrics['recall']:.6f}, F1={lr_metrics['f1']:.6f}")

    # Step 6 Leakage Check Demonstrated Early: Compare non-Audit_Risk (with composite formulas) vs raw-only
    comp_oof = _cv_oof_probs(
        lambda: xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=RANDOM_SEED, eval_metric="logloss"),
        train_df,
        y_train,
        NON_AUDIT_RISK_FEATURES,
    )
    comp_pr = float(average_precision_score(y_train, comp_oof))
    print(f"\n[Leakage Audit] Using composite risk-formula columns (Inherent_Risk, CONTROL_RISK, Score*, Risk_*) yields 5-fold CV PR-AUC = {comp_pr:.6f}!")
    print("  -> Because Audit_Risk = Inherent_Risk * CONTROL_RISK * Detection_Risk (776/776 exact) and Risk = (Audit_Risk >= 1.0),")
    print("     those composite columns deterministically leak the label. Proceeding with clean RAW audit inputs only!")

    # Step 4: Compare XGBoost, LightGBM, CatBoost, RandomForest on RAW_FEATURES (5-fold CV)
    models_step4 = {
        "XGBoost": lambda: xgb.XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            eval_metric="aucpr", random_state=RANDOM_SEED, n_jobs=1,
        ),
        "LightGBM": lambda: lgb.LGBMClassifier(
            n_estimators=120, max_depth=4, num_leaves=15, learning_rate=0.05,
            class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1, verbose=-1,
        ),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=200, depth=4, learning_rate=0.05, auto_class_weights="Balanced",
            random_seed=RANDOM_SEED, thread_count=2, verbose=False,
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=1,
        ),
    }

    step4_rows = []
    for name, fn in models_step4.items():
        oof = _cv_oof_probs(fn, train_df, y_train, RAW_FEATURES)
        m = compute_metrics(y_train, oof, threshold=0.5)
        step4_rows.append((name, m))
        log_experiment("uci_audit", "step4_compare", name, "cv5_train", m, 0.5, f"{len(RAW_FEATURES)} raw leak-free features")

    step4_rows.sort(key=lambda r: r[1]["pr_auc"], reverse=True)
    print("\n[Step 4] 5-Fold Stratified CV Comparison (raw leak-free features):")
    print(f"{'Model':<15} | {'PR-AUC':>9} | {'Precision':>9} | {'Recall':>9} | {'F1':>9}")
    print("-" * 62)
    for name, m in step4_rows:
        print(f"{name:<15} | {m['pr_auc']:>9.6f} | {m['precision']:>9.6f} | {m['recall']:>9.6f} | {m['f1']:>9.6f}")

    # Step 5: Light Optuna tuning (30 trials, shallow models) + engineered raw features check
    best_two = [step4_rows[0][0], step4_rows[1][0]]
    current_features = list(RAW_FEATURES)
    base_cv_pr = step4_rows[0][1]["pr_auc"]
    for cand_name, cand_cols in [("log_Money_Value", ["log_Money_Value"]), ("para_sum", ["para_sum"])]:
        cand_oof = _cv_oof_probs(models_step4[best_two[0]], train_df, y_train, current_features + cand_cols)
        cand_pr = float(average_precision_score(y_train, cand_oof))
        keep = cand_pr > base_cv_pr
        print(f"  [Step 5 feature check] + {cand_name}: CV PR-AUC={cand_pr:.6f} ({cand_pr - base_cv_pr:+.6f}) -> {'KEEP' if keep else 'DROP'}")
        if keep:
            current_features = current_features + cand_cols
            base_cv_pr = cand_pr

    def tune_model(model_name: str, n_trials: int = 30):
        def objective(trial: optuna.Trial) -> float:
            if model_name == "XGBoost":
                fn = lambda: xgb.XGBClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 50, 220),
                    max_depth=trial.suggest_int("max_depth", 2, 5),
                    learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                    subsample=trial.suggest_float("subsample", 0.7, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                    random_state=RANDOM_SEED, n_jobs=1,
                )
            elif model_name == "LightGBM":
                fn = lambda: lgb.LGBMClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 50, 220),
                    max_depth=trial.suggest_int("max_depth", 2, 5),
                    num_leaves=trial.suggest_int("num_leaves", 4, 20),
                    learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                    min_child_samples=trial.suggest_int("min_child_samples", 5, 25),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1, verbose=-1,
                )
            elif model_name == "CatBoost":
                fn = lambda: CatBoostClassifier(
                    iterations=trial.suggest_int("iterations", 80, 300),
                    depth=trial.suggest_int("depth", 2, 5),
                    learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
                    auto_class_weights="Balanced", random_seed=RANDOM_SEED, thread_count=2, verbose=False,
                )
            else:
                fn = lambda: RandomForestClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 100, 350),
                    max_depth=trial.suggest_int("max_depth", 3, 10),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 10),
                    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1,
                )
            oof = _cv_oof_probs(fn, train_df, y_train, current_features)
            return float(average_precision_score(y_train, oof))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        study.optimize(objective, n_trials=n_trials)
        return study.best_value, study.best_params

    tuned_candidates = []
    for mname in best_two:
        best_pr, best_params = tune_model(mname, n_trials=30)
        tuned_candidates.append((mname, best_pr, best_params))
        print(f"  [Step 5 Optuna-30] {mname}: best CV PR-AUC={best_pr:.6f} | params={best_params}")

    tuned_candidates.sort(key=lambda x: x[1], reverse=True)
    winner_name, winner_cv_pr, winner_params = tuned_candidates[0]

    def build_winner_est():
        if winner_name == "XGBoost":
            return xgb.XGBClassifier(**winner_params, random_state=RANDOM_SEED, n_jobs=1)
        if winner_name == "LightGBM":
            return lgb.LGBMClassifier(**winner_params, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1, verbose=-1)
        if winner_name == "CatBoost":
            return CatBoostClassifier(**winner_params, auto_class_weights="Balanced", random_seed=RANDOM_SEED, thread_count=2, verbose=False)
        return RandomForestClassifier(**winner_params, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)

    winner_oof = _cv_oof_probs(build_winner_est, train_df, y_train, current_features)
    winner_cv_metrics = compute_metrics(y_train, winner_oof, threshold=0.5)
    log_experiment("uci_audit", "step5_optuna_30", f"{winner_name}(Optuna-30)", "cv5_train", winner_cv_metrics, 0.5, f"params={winner_params}")

    # Step 6: Leave-one-feature-out ablation on CV
    print(f"\n[Step 6] Leave-One-Feature-Out CV Ablation ({winner_name}, baseline CV PR-AUC={winner_cv_metrics['pr_auc']:.6f}):")
    for feat in current_features:
        sub_cols = [c for c in current_features if c != feat]
        sub_oof = _cv_oof_probs(build_winner_est, train_df, y_train, sub_cols)
        sub_pr = float(average_precision_score(y_train, sub_oof))
        print(f"  - drop {feat:<18}: CV PR-AUC={sub_pr:.6f} ({sub_pr - winner_cv_metrics['pr_auc']:+.6f})")

    # Step 7: Calibrate on OOF validation probabilities, choose threshold on OOF, fit full train, eval test ONCE
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(winner_oof, y_train)
    oof_cal = calibrator.predict(winner_oof)
    threshold = select_best_f1_threshold(y_train, oof_cal)
    val_metrics = compute_metrics(y_train, oof_cal, threshold=threshold)

    final_prep = build_uci_preprocessor(current_features)
    X_tr_full = final_prep.fit_transform(train_df[current_features])
    final_clf = build_winner_est()
    final_clf.fit(X_tr_full, y_train)
    model_pipeline = Pipeline([("preprocess", final_prep), ("clf", final_clf)])

    test_raw_prob = model_pipeline.predict_proba(test_df[current_features])[:, 1]
    test_cal_prob = calibrator.predict(test_raw_prob)
    test_metrics = compute_metrics(y_test, test_cal_prob, threshold=threshold)
    test_cm = confusion_matrix(y_test, (test_cal_prob >= threshold).astype(int))

    log_experiment("uci_audit", "step7_final_val", f"{winner_name}+Isotonic", "cv5_oof", val_metrics, threshold, "calibrated on 5-fold OOF")
    log_experiment("uci_audit", "step7_final_test", f"{winner_name}+Isotonic", "test", test_metrics, threshold, "evaluated held-out 20% stratified test once")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "uci_audit.joblib"
    joblib.dump(
        {
            "model": model_pipeline,
            "calibrator": calibrator,
            "threshold": float(threshold),
            "features": list(current_features),
        },
        bundle_path,
    )

    card_path = RESULTS_DIR / "model_card_uci_audit.md"
    card_text = "\n".join(
        [
            "# Model Card: UCI Audit Risk Model",
            "",
            "## Overview",
            f"- **Dataset:** `data/UCI Audit Data Database/audit_data/audit_risk.csv` ({len(df)} rows, 39.3041% positive `Risk`)",
            f"- **Winning Model:** `{winner_name}` + `IsotonicRegression` calibrator",
            f"- **Random Seed:** `{RANDOM_SEED}`",
            "- **Bundle Path:** `models/uci_audit.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
            f"- **Selected Threshold (OOF Validation F1-optimal):** `{threshold:.6f}`",
            "",
            "## Split & Leakage Controls",
            f"- **Stratified Split (80/20):** {len(train_df)} train rows (evaluated via 5-fold StratifiedKFold CV) / {len(test_df)} held-out test rows.",
            "- **Dropped Leakage Columns:** `Audit_Risk` (required by `AGENTS.md`), constant `Detection_Risk`, and composite formula outputs (`Inherent_Risk`, `CONTROL_RISK`, `Score*`, `Risk_*`, `TOTAL`) because `Audit_Risk = Inherent_Risk * CONTROL_RISK * Detection_Risk` deterministically reproduces `Risk` on 776/776 rows.",
            f"- **Leakage Check Proof:** Including composite formula columns inflated 5-fold CV PR-AUC to `{comp_pr:.6f}`; restricting to raw audit discrepancy inputs yields honest generalization.",
            "",
            f"## Features ({len(current_features)})",
            ", ".join(f"`{f}`" for f in current_features),
            "",
            "## Evaluation Metrics",
            "",
            "| Split | PR-AUC | Precision | Recall | F1 | Threshold |",
            "|---|---|---|---|---|---|",
            f"| 5-Fold OOF Validation (calibrated) | {val_metrics['pr_auc']:.6f} | {val_metrics['precision']:.6f} | {val_metrics['recall']:.6f} | {val_metrics['f1']:.6f} | {threshold:.4f} |",
            f"| Stratified Test (evaluated once) | {test_metrics['pr_auc']:.6f} | {test_metrics['precision']:.6f} | {test_metrics['recall']:.6f} | {test_metrics['f1']:.6f} | {threshold:.4f} |",
            "",
            "### Test Confusion Matrix",
            f"- TN: {int(test_cm[0, 0])} | FP: {int(test_cm[0, 1])}",
            f"- FN: {int(test_cm[1, 0])} | TP: {int(test_cm[1, 1])}",
            "",
            "## Limitations",
            "- Small sample size (776 total firms, 156 held-out test rows) from Indian audit engagements (`LOCATION_ID`, `Sector_score`); does not represent US SMB general ledgers.",
        ]
    )
    card_path.write_text(card_text, encoding="utf-8")

    print(f"\n[Step 7] Final UCI Audit ({winner_name} + Isotonic) | threshold={threshold:.6f}")
    print(f"  OOF Val -> PR-AUC={val_metrics['pr_auc']:.6f}, P={val_metrics['precision']:.6f}, R={val_metrics['recall']:.6f}, F1={val_metrics['f1']:.6f}")
    print(f"  Test    -> PR-AUC={test_metrics['pr_auc']:.6f}, P={test_metrics['precision']:.6f}, R={test_metrics['recall']:.6f}, F1={test_metrics['f1']:.6f}")
    print(f"  Test CM: TN={test_cm[0, 0]} FP={test_cm[0, 1]} FN={test_cm[1, 0]} TP={test_cm[1, 1]}")
    print(f"Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run_uci_pipeline()
