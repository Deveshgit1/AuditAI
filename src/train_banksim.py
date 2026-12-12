"""BankSim fraud detection training pipeline (Steps 3-7).

Implements strictly causal (past-step-only) feature engineering, deterministic
time splitting on `step`, model comparison, Optuna tuning, skeptical challenge
(ablation/leakage check), isotonic calibration, and model card generation.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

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
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Bank Simulator" / "bs140513_032310.csv"
EXPERIMENTS_CSV = ROOT / "results" / "experiments.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
STEP5_CONFIG_PATH = RESULTS_DIR / "banksim_step5_best.json"
TARGET_COL = "fraud"

# Time split boundaries on `step` (0..179): ~56% train, ~22% val, ~22% test
TRAIN_MAX_STEP = 107
VAL_MAX_STEP = 143

BASE_NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "age_num",
    "step_hour",
    "cust_past_tx_count",
    "cust_past_mean_amount",
    "cust_amount_to_past_mean",
    "cust_steps_since_last",
    "merch_past_tx_count",
    "merch_past_mean_amount",
    "merch_amount_to_past_mean",
    "cust_merch_past_tx_count",
    "is_new_merchant_for_cust",
]

CANDIDATE_FEATURE_GROUPS = {
    "cust_dispersion": [
        "cust_past_max_amount",
        "cust_amount_to_past_max",
        "cust_past_std_amount",
        "cust_amount_zscore",
    ],
    "cust_category_novelty": [
        "cust_cat_past_tx_count",
        "is_new_cat_for_cust",
    ],
    "category_amount_context": [
        "cat_past_mean_amount",
        "amount_to_cat_past_mean",
    ],
    "merch_dispersion": [
        "merch_past_std_amount",
        "merch_amount_zscore",
    ],
}

CATEGORICAL_FEATURES = [
    "gender",
    "category",
]

ALL_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_banksim_raw(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load BankSim CSV read-only and strip surrounding single quotes from string fields."""
    df = pd.read_csv(csv_path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().str.strip("'")
    return df


def _past_step_rich_stats(
    df: pd.DataFrame,
    group_cols: list[str],
    prefix: str,
    include_dispersion: bool = False,
) -> pd.DataFrame:
    """Compute strictly past-step (step < current_step) count, mean, and optional std/max."""
    agg = (
        df.assign(_amt_sq=df["amount"] ** 2)
        .groupby(group_cols + ["step"], sort=True, as_index=False)
        .agg(
            _step_cnt=("amount", "count"),
            _step_sum=("amount", "sum"),
            _step_sq_sum=("_amt_sq", "sum"),
            _step_max=("amount", "max"),
        )
        .sort_values(group_cols + ["step"], kind="mergesort")
    )
    grouped = agg.groupby(group_cols, sort=False)
    past_cnt = grouped["_step_cnt"].cumsum() - agg["_step_cnt"]
    past_sum = grouped["_step_sum"].cumsum() - agg["_step_sum"]

    agg[f"{prefix}_past_tx_count"] = past_cnt
    agg[f"{prefix}_past_mean_amount"] = np.where(past_cnt > 0, past_sum / np.maximum(past_cnt, 1), np.nan)

    keep_cols = group_cols + ["step", f"{prefix}_past_tx_count", f"{prefix}_past_mean_amount"]
    if include_dispersion:
        past_sq_sum = grouped["_step_sq_sum"].cumsum() - agg["_step_sq_sum"]
        past_mean = np.where(past_cnt > 0, past_sum / np.maximum(past_cnt, 1), 0.0)
        past_var = np.where(
            past_cnt > 1,
            np.maximum(0.0, (past_sq_sum / np.maximum(past_cnt, 1)) - (past_mean ** 2)),
            0.0,
        )
        agg[f"{prefix}_past_std_amount"] = np.sqrt(past_var)
        # Strictly past-step cumulative max via shift(1) within entity group
        agg[f"{prefix}_past_max_amount"] = grouped["_step_max"].transform(
            lambda s: s.cummax().shift(1)
        ).fillna(0.0)
        keep_cols.extend([f"{prefix}_past_std_amount", f"{prefix}_past_max_amount"])

    return agg[keep_cols]


def build_banksim_features(df: pd.DataFrame, include_extended: bool = True) -> pd.DataFrame:
    """Build strictly past-only behavioral features from BankSim transactions.

    Never inspects the target column (`fraud`) and drops constant zip columns.
    """
    work = df.copy()
    for col in work.select_dtypes(include=["object", "string"]).columns:
        work[col] = work[col].astype(str).str.strip().str.strip("'")

    work = work.sort_values("step", kind="mergesort").reset_index(drop=True)
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)

    # Current-row non-target attributes (constant zipcodeOri & zipMerchant are excluded)
    work["log_amount"] = np.log1p(np.clip(work["amount"], 0.0, None))
    work["age_num"] = pd.to_numeric(work["age"], errors="coerce")
    work["step_hour"] = pd.to_numeric(work["step"], errors="coerce").fillna(0).astype(int) % 24

    # Strictly past-step (step < current_step) statistics
    cust_stats = _past_step_rich_stats(work, ["customer"], "cust", include_dispersion=include_extended)
    merch_stats = _past_step_rich_stats(work, ["merchant"], "merch", include_dispersion=include_extended)
    pair_stats = _past_step_rich_stats(work, ["customer", "merchant"], "cust_merch", include_dispersion=False)

    cust_steps = (
        work[["customer", "step"]]
        .drop_duplicates()
        .sort_values(["customer", "step"], kind="mergesort")
    )
    cust_steps["cust_steps_since_last"] = cust_steps.groupby("customer", sort=False)["step"].diff().fillna(-1.0)

    work = work.merge(cust_stats, on=["customer", "step"], how="left")
    work = work.merge(merch_stats, on=["merchant", "step"], how="left")
    work = work.merge(
        pair_stats[["customer", "merchant", "step", "cust_merch_past_tx_count"]],
        on=["customer", "merchant", "step"],
        how="left",
    )
    work = work.merge(cust_steps, on=["customer", "step"], how="left")

    work["cust_amount_to_past_mean"] = np.where(
        work["cust_past_mean_amount"].fillna(0) > 0,
        work["amount"] / work["cust_past_mean_amount"],
        1.0,
    )
    work["merch_amount_to_past_mean"] = np.where(
        work["merch_past_mean_amount"].fillna(0) > 0,
        work["amount"] / work["merch_past_mean_amount"],
        1.0,
    )
    work["is_new_merchant_for_cust"] = (work["cust_merch_past_tx_count"] == 0).astype(int)

    if include_extended:
        cust_cat_stats = _past_step_rich_stats(work, ["customer", "category"], "cust_cat", include_dispersion=False)
        cat_stats = _past_step_rich_stats(work, ["category"], "cat", include_dispersion=False)
        work = work.merge(
            cust_cat_stats[["customer", "category", "step", "cust_cat_past_tx_count"]],
            on=["customer", "category", "step"],
            how="left",
        )
        work = work.merge(
            cat_stats[["category", "step", "cat_past_mean_amount"]],
            on=["category", "step"],
            how="left",
        )
        work["is_new_cat_for_cust"] = (work["cust_cat_past_tx_count"] == 0).astype(int)
        work["cat_past_mean_amount"] = work["cat_past_mean_amount"].fillna(0.0)
        work["amount_to_cat_past_mean"] = np.where(
            work["cat_past_mean_amount"] > 0,
            work["amount"] / work["cat_past_mean_amount"],
            1.0,
        )
        work["cust_amount_to_past_max"] = np.where(
            work["cust_past_max_amount"] > 0,
            work["amount"] / work["cust_past_max_amount"],
            1.0,
        )
        work["cust_amount_zscore"] = np.where(
            work["cust_past_tx_count"] > 0,
            (work["amount"] - work["cust_past_mean_amount"].fillna(0.0)) / (work["cust_past_std_amount"].fillna(0.0) + 1.0),
            0.0,
        )
        work["merch_amount_zscore"] = np.where(
            work["merch_past_tx_count"] > 0,
            (work["amount"] - work["merch_past_mean_amount"].fillna(0.0)) / (work["merch_past_std_amount"].fillna(0.0) + 1.0),
            0.0,
        )

    work["cust_past_mean_amount"] = work["cust_past_mean_amount"].fillna(0.0)
    work["merch_past_mean_amount"] = work["merch_past_mean_amount"].fillna(0.0)

    assert TARGET_COL not in ALL_FEATURES, "Target column must never appear in features!"
    return work


def time_split_banksim(featured_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split BankSim chronologically by `step` into train, validation, and test sets."""
    train_df = featured_df[featured_df["step"] <= TRAIN_MAX_STEP].copy()
    val_df = featured_df[(featured_df["step"] > TRAIN_MAX_STEP) & (featured_df["step"] <= VAL_MAX_STEP)].copy()
    test_df = featured_df[featured_df["step"] > VAL_MAX_STEP].copy()
    return train_df, val_df, test_df


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute PR-AUC, precision, recall, and F1 (never accuracy)."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the probability threshold maximizing validation F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def log_experiment(
    dataset: str,
    stage: str,
    model_name: str,
    split: str,
    metrics: dict[str, float],
    threshold: float,
    notes: str = "",
) -> None:
    """Append an experiment row to results/experiments.csv."""
    EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = EXPERIMENTS_CSV.exists()
    fieldnames = [
        "timestamp_utc",
        "dataset",
        "stage",
        "model",
        "split",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "seed",
        "notes",
    ]
    with open(EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "dataset": dataset,
                "stage": stage,
                "model": model_name,
                "split": split,
                "pr_auc": f"{metrics['pr_auc']:.6f}",
                "precision": f"{metrics['precision']:.6f}",
                "recall": f"{metrics['recall']:.6f}",
                "f1": f"{metrics['f1']:.6f}",
                "threshold": f"{threshold:.4f}",
                "seed": RANDOM_SEED,
                "notes": notes,
            }
        )


def build_linear_preprocessor(num_cols: list[str] | None = None) -> ColumnTransformer:
    """Build imputation + scaling + one-hot preprocessing for linear models."""
    nums = num_cols or BASE_NUMERIC_FEATURES
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                nums,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def build_tree_preprocessor(feature_cols: list[str] | None = None) -> ColumnTransformer:
    """Build imputation + one-hot preprocessing for tree-based models."""
    cols = feature_cols or ALL_FEATURES
    num_cols = [c for c in cols if c not in CATEGORICAL_FEATURES]
    cat_cols = [c for c in cols if c in CATEGORICAL_FEATURES]
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(transformers=transformers)


def _fit_catboost_eval(X_train, y_train, X_val, y_val, params: dict) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=params.get("iterations", 800),
        learning_rate=params.get("learning_rate", 0.05),
        depth=params.get("depth", 6),
        l2_leaf_reg=params.get("l2_leaf_reg", 3.0),
        random_strength=params.get("random_strength", 1.0),
        subsample=params.get("subsample", 0.8),
        auto_class_weights="Balanced",
        eval_metric="PRAUC",
        early_stopping_rounds=40,
        random_seed=RANDOM_SEED,
        thread_count=-1,
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    return model


def _fit_xgb_eval(X_train, y_train, X_val, y_val, scale_pos_weight: float, params: dict) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=params.get("n_estimators", 1000),
        learning_rate=params.get("learning_rate", 0.05),
        max_depth=params.get("max_depth", 6),
        min_child_weight=params.get("min_child_weight", 1.0),
        subsample=params.get("subsample", 0.8),
        colsample_bytree=params.get("colsample_bytree", 0.8),
        reg_alpha=params.get("reg_alpha", 0.0),
        reg_lambda=params.get("reg_lambda", 1.0),
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def run_step3_baseline() -> None:
    raw_df = load_banksim_raw()
    featured_df = build_banksim_features(raw_df, include_extended=False)
    train_df, val_df, test_df = time_split_banksim(featured_df)

    assert TARGET_COL not in ALL_FEATURES
    assert train_df["step"].max() < val_df["step"].min() <= val_df["step"].max() < test_df["step"].min()

    X_train, y_train = train_df[ALL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df[TARGET_COL].to_numpy()

    pipeline = Pipeline(
        [
            ("preprocess", build_linear_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    pipeline.fit(X_train, y_train)
    val_prob = pipeline.predict_proba(X_val)[:, 1]
    val_metrics = compute_metrics(y_val, val_prob, threshold=0.5)

    log_experiment(
        dataset="banksim",
        stage="step3_baseline",
        model_name="LogisticRegression(balanced)",
        split="validation",
        metrics=val_metrics,
        threshold=0.5,
        notes=f"{len(ALL_FEATURES)} past-only features; time split step<=107 / 108..143",
    )

    print(f"Dataset: BankSim ({len(raw_df):,} rows)")
    print(
        f"Time Split -> Train (step<=107): {len(train_df):,} rows ({int(y_train.sum()):,} fraud) | "
        f"Val (step 108-143): {len(val_df):,} rows ({int(y_val.sum()):,} fraud) | "
        f"Test held out (step>=144): {len(test_df):,} rows"
    )
    print(f"Target column '{TARGET_COL}' in features: {TARGET_COL in ALL_FEATURES}")
    print(f"Features ({len(ALL_FEATURES)}): {ALL_FEATURES}")
    print("\nValidation Metrics (LogisticRegression balanced, threshold=0.50):")
    print(f"  PR-AUC:    {val_metrics['pr_auc']:.6f}")
    print(f"  Precision: {val_metrics['precision']:.6f}")
    print(f"  Recall:    {val_metrics['recall']:.6f}")
    print(f"  F1:        {val_metrics['f1']:.6f}")


def run_step4_compare() -> None:
    raw_df = load_banksim_raw()
    featured_df = build_banksim_features(raw_df, include_extended=False)
    train_df, val_df, _ = time_split_banksim(featured_df)

    assert TARGET_COL not in ALL_FEATURES
    X_train_raw, y_train = train_df[ALL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val_raw, y_val = val_df[ALL_FEATURES], val_df[TARGET_COL].to_numpy()

    preprocessor = build_tree_preprocessor(ALL_FEATURES)
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)

    scale_pos_weight = int((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))
    results = []

    xgb_model = _fit_xgb_eval(X_train, y_train, X_val, y_val, scale_pos_weight, {})
    xgb_metrics = compute_metrics(y_val, xgb_model.predict_proba(X_val)[:, 1], threshold=0.5)
    xgb_best_iter = int(getattr(xgb_model, "best_iteration", xgb_model.n_estimators - 1)) + 1
    results.append(("XGBoost", xgb_metrics, f"early_stop best_iter={xgb_best_iter}"))

    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        metric="average_precision",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    lgb_metrics = compute_metrics(y_val, lgb_model.predict_proba(X_val)[:, 1], threshold=0.5)
    lgb_best_iter = int(getattr(lgb_model, "best_iteration_", lgb_model.n_estimators) or lgb_model.n_estimators)
    results.append(("LightGBM", lgb_metrics, f"early_stop best_iter={lgb_best_iter}"))

    cb_model = _fit_catboost_eval(X_train, y_train, X_val, y_val, {"iterations": 1000})
    cb_metrics = compute_metrics(y_val, cb_model.predict_proba(X_val)[:, 1], threshold=0.5)
    cb_best_iter = int(cb_model.get_best_iteration() or 0) + 1
    results.append(("CatBoost", cb_metrics, f"early_stop best_iter={cb_best_iter}"))

    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_metrics = compute_metrics(y_val, rf_model.predict_proba(X_val)[:, 1], threshold=0.5)
    results.append(("RandomForest", rf_metrics, "n_estimators=300, max_depth=16"))

    results.sort(key=lambda r: r[1]["pr_auc"], reverse=True)
    for model_name, metrics, note in results:
        log_experiment("banksim", "step4_compare", model_name, "validation", metrics, 0.5, f"{len(ALL_FEATURES)} past-only features; {note}")

    print(f"BankSim Step 4 Validation Comparison (n_val={len(val_df):,}, fraud={int(y_val.sum()):,}, threshold=0.50):")
    print(f"{'Model':<15} | {'PR-AUC':>9} | {'Precision':>9} | {'Recall':>9} | {'F1':>9} | Notes")
    print("-" * 86)
    for model_name, metrics, note in results:
        print(
            f"{model_name:<15} | {metrics['pr_auc']:>9.6f} | {metrics['precision']:>9.6f} | "
            f"{metrics['recall']:>9.6f} | {metrics['f1']:>9.6f} | {note}"
        )


def run_step5_improve() -> None:
    raw_df = load_banksim_raw()
    featured_df = build_banksim_features(raw_df, include_extended=True)
    train_df, val_df, _ = time_split_banksim(featured_df)

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    scale_pos_weight = int((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))

    # 1. Feature selection on validation PR-AUC using XGBoost (fast, deterministic)
    def eval_xgb_feature_set(cols: list[str]) -> float:
        prep = build_tree_preprocessor(cols)
        Xt = prep.fit_transform(train_df[cols]).astype(np.float32)
        Xv = prep.transform(val_df[cols]).astype(np.float32)
        m = _fit_xgb_eval(Xt, y_train, Xv, y_val, scale_pos_weight, {})
        return float(average_precision_score(y_val, m.predict_proba(Xv)[:, 1]))

    current_features = list(ALL_FEATURES)
    best_feat_pr = eval_xgb_feature_set(current_features)
    print(f"Step 5 Feature Ablation Baseline (XGBoost, {len(current_features)} base features): Val PR-AUC = {best_feat_pr:.6f}")

    kept_groups = []
    for group_name, new_cols in CANDIDATE_FEATURE_GROUPS.items():
        candidate_features = current_features + new_cols
        cand_pr = eval_xgb_feature_set(candidate_features)
        delta = cand_pr - best_feat_pr
        keep = cand_pr > best_feat_pr
        status = "KEEP" if keep else "DROP"
        print(f"  + {group_name} ({new_cols}): Val PR-AUC = {cand_pr:.6f} ({delta:+.6f}) -> {status}")
        if keep:
            current_features = candidate_features
            best_feat_pr = cand_pr
            kept_groups.append(group_name)

    assert TARGET_COL not in current_features
    prep = build_tree_preprocessor(current_features)
    X_train = prep.fit_transform(train_df[current_features]).astype(np.float32)
    X_val = prep.transform(val_df[current_features]).astype(np.float32)

    # 2. Tune best two models from Step 4 (CatBoost & XGBoost) with Optuna, 50 trials each
    def xgb_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 1000,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        }
        m = _fit_xgb_eval(X_train, y_train, X_val, y_val, scale_pos_weight, params)
        return float(average_precision_score(y_val, m.predict_proba(X_val)[:, 1]))

    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    xgb_study.optimize(xgb_objective, n_trials=50)
    xgb_best = _fit_xgb_eval(X_train, y_train, X_val, y_val, scale_pos_weight, xgb_study.best_params)
    xgb_prob = xgb_best.predict_proba(X_val)[:, 1]
    xgb_metrics = compute_metrics(y_val, xgb_prob, threshold=0.5)
    xgb_best_iter = int(getattr(xgb_best, "best_iteration", xgb_best.n_estimators - 1)) + 1
    log_experiment(
        "banksim",
        "step5_optuna_50",
        "XGBoost(Optuna-50)",
        "validation",
        xgb_metrics,
        0.5,
        f"{len(current_features)} features ({kept_groups}); best_iter={xgb_best_iter}; params={xgb_study.best_params}",
    )
    print(f"\nXGBoost Optuna (50 trials) Best Val PR-AUC: {xgb_metrics['pr_auc']:.6f} | best_iter={xgb_best_iter}")
    print(f"  Best params: {xgb_study.best_params}")

    def cb_objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": 700,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        m = _fit_catboost_eval(X_train, y_train, X_val, y_val, params)
        return float(average_precision_score(y_val, m.predict_proba(X_val)[:, 1]))

    cb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    cb_study.optimize(cb_objective, n_trials=50)
    cb_best = _fit_catboost_eval(X_train, y_train, X_val, y_val, {**cb_study.best_params, "iterations": 1000})
    cb_prob = cb_best.predict_proba(X_val)[:, 1]
    cb_metrics = compute_metrics(y_val, cb_prob, threshold=0.5)
    cb_best_iter = int(cb_best.get_best_iteration() or 0) + 1
    log_experiment(
        "banksim",
        "step5_optuna_50",
        "CatBoost(Optuna-50)",
        "validation",
        cb_metrics,
        0.5,
        f"{len(current_features)} features ({kept_groups}); best_iter={cb_best_iter}; params={cb_study.best_params}",
    )
    print(f"\nCatBoost Optuna (50 trials) Best Val PR-AUC: {cb_metrics['pr_auc']:.6f} | best_iter={cb_best_iter}")
    print(f"  Best params: {cb_study.best_params}")

    winner = "CatBoost" if cb_metrics["pr_auc"] >= xgb_metrics["pr_auc"] else "XGBoost"
    STEP5_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "features": current_features,
        "kept_groups": kept_groups,
        "winner": winner,
        "xgb_best_params": {**xgb_study.best_params, "best_iter": xgb_best_iter, "val_pr_auc": xgb_metrics["pr_auc"]},
        "cb_best_params": {**cb_study.best_params, "best_iter": cb_best_iter, "val_pr_auc": cb_metrics["pr_auc"]},
    }
    STEP5_CONFIG_PATH.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    print(f"\nStep 5 Winner: {winner} | Saved config to {STEP5_CONFIG_PATH.relative_to(ROOT)}")


def _load_step5_config() -> dict:
    if STEP5_CONFIG_PATH.exists():
        return json.loads(STEP5_CONFIG_PATH.read_text(encoding="utf-8"))
    return {"features": ALL_FEATURES, "winner": "CatBoost", "cb_best_params": {}, "xgb_best_params": {}}


def _fit_winner_model(X_train, y_train, X_val, y_val, cfg: dict):
    winner = cfg.get("winner", "CatBoost")
    scale_pos_weight = int((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))
    if winner == "XGBoost":
        params = dict(cfg.get("xgb_best_params", {}))
        params.pop("best_iter", None)
        params.pop("val_pr_auc", None)
        return winner, _fit_xgb_eval(X_train, y_train, X_val, y_val, scale_pos_weight, params)
    params = dict(cfg.get("cb_best_params", {}))
    params.pop("best_iter", None)
    params.pop("val_pr_auc", None)
    params["iterations"] = 1000
    return winner, _fit_catboost_eval(X_train, y_train, X_val, y_val, params)


def run_step6_challenge() -> None:
    cfg = _load_step5_config()
    features = cfg["features"]

    raw_df = load_banksim_raw()
    featured_df = build_banksim_features(raw_df, include_extended=True)
    train_df, val_df, test_df = time_split_banksim(featured_df)

    # Split integrity & leakage checks (no test set evaluation!)
    assert TARGET_COL not in features
    assert set(train_df["customer"]).intersection(set(val_df["customer"]))  # expected recurring customers
    assert train_df["step"].max() < val_df["step"].min() <= val_df["step"].max() < test_df["step"].min()

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()

    prep = build_tree_preprocessor(features)
    X_train = prep.fit_transform(train_df[features]).astype(np.float32)
    X_val = prep.transform(val_df[features]).astype(np.float32)

    winner_name, full_model = _fit_winner_model(X_train, y_train, X_val, y_val, cfg)
    train_pr = float(average_precision_score(y_train, full_model.predict_proba(X_train)[:, 1]))
    val_pr = float(average_precision_score(y_val, full_model.predict_proba(X_val)[:, 1]))

    print(f"=== Step 6 Skeptical Review ({winner_name}) ===")
    print(f"Time split strictly non-overlapping: train max step={int(train_df['step'].max())} < val min step={int(val_df['step'].min())}")
    print(f"Target '{TARGET_COL}' absent from features: {TARGET_COL not in features}")
    print(f"Train PR-AUC: {train_pr:.6f} | Validation PR-AUC: {val_pr:.6f} | Gap: {train_pr - val_pr:+.6f}")
    if val_pr >= 0.99:
        print("WARNING: Validation PR-AUC >= 0.99; suspected leakage — inspect feature drops closely!")
    else:
        print("PR-AUC is strong (< 0.99) without near-1.0 leakage signature.")

    # Map transformed column importances back to original raw features
    transformed_names = list(prep.get_feature_names_out())
    importances = full_model.get_feature_importance() if winner_name == "CatBoost" else full_model.feature_importances_
    raw_imp: dict[str, float] = {f: 0.0 for f in features}
    for tname, imp in zip(transformed_names, importances):
        clean_tname = tname.split("__", 1)[-1]
        matched = next((f for f in features if clean_tname == f or clean_tname.startswith(f"{f}_")), None)
        if matched:
            raw_imp[matched] += float(imp)

    top_features = [f for f, _ in sorted(raw_imp.items(), key=lambda x: x[1], reverse=True)[:8]]
    print("\nLeave-One-Feature-Out Ablation on Validation (Top 8 Features):")
    print(f"{'Removed Feature':<28} | {'Importance':>10} | {'Val PR-AUC':>10} | {'Delta':>10}")
    print("-" * 68)
    for feat in top_features:
        sub_cols = [c for c in features if c != feat]
        sub_prep = build_tree_preprocessor(sub_cols)
        Xt_sub = sub_prep.fit_transform(train_df[sub_cols]).astype(np.float32)
        Xv_sub = sub_prep.transform(val_df[sub_cols]).astype(np.float32)
        _, sub_model = _fit_winner_model(Xt_sub, y_train, Xv_sub, y_val, cfg)
        sub_pr = float(average_precision_score(y_val, sub_model.predict_proba(Xv_sub)[:, 1]))
        print(f"{feat:<28} | {raw_imp[feat]:>10.4f} | {sub_pr:>10.6f} | {sub_pr - val_pr:>+10.6f}")


def run_step7_finalize() -> None:
    cfg = _load_step5_config()
    features = cfg["features"]

    raw_df = load_banksim_raw()
    featured_df = build_banksim_features(raw_df, include_extended=True)
    train_df, val_df, test_df = time_split_banksim(featured_df)

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    prep = build_tree_preprocessor(features)
    X_train = prep.fit_transform(train_df[features]).astype(np.float32)
    X_val = prep.transform(val_df[features]).astype(np.float32)

    winner_name, clf = _fit_winner_model(X_train, y_train, X_val, y_val, cfg)
    model_pipeline = Pipeline([("preprocess", prep), ("clf", clf)])

    # Calibrate on validation probabilities using IsotonicRegression
    val_raw_prob = model_pipeline.predict_proba(val_df[features])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_raw_prob, y_val)
    val_cal_prob = calibrator.predict(val_raw_prob)

    threshold = select_best_f1_threshold(y_val, val_cal_prob)
    val_metrics = compute_metrics(y_val, val_cal_prob, threshold=threshold)

    # Evaluate test ONCE at the end
    test_raw_prob = model_pipeline.predict_proba(test_df[features])[:, 1]
    test_cal_prob = calibrator.predict(test_raw_prob)
    test_metrics = compute_metrics(y_test, test_cal_prob, threshold=threshold)
    test_cm = confusion_matrix(y_test, (test_cal_prob >= threshold).astype(int))

    log_experiment(
        "banksim",
        "step7_final_val",
        f"{winner_name}+Isotonic",
        "validation",
        val_metrics,
        threshold,
        f"{len(features)} features; calibrated on validation",
    )
    log_experiment(
        "banksim",
        "step7_final_test",
        f"{winner_name}+Isotonic",
        "test",
        test_metrics,
        threshold,
        f"{len(features)} features; evaluated test once",
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "banksim.joblib"
    bundle = {
        "model": model_pipeline,
        "calibrator": calibrator,
        "threshold": float(threshold),
        "features": list(features),
    }
    joblib.dump(bundle, bundle_path)

    card_path = RESULTS_DIR / "model_card_banksim.md"
    card_text = "\n".join(
        [
            "# Model Card: BankSim Fraud Risk Model",
            "",
            "## Overview",
            f"- **Dataset:** `data/Bank Simulator/bs140513_032310.csv` ({len(raw_df):,} rows, 1.2108% fraud)",
            f"- **Winning Model:** `{winner_name}` + `IsotonicRegression` calibrator",
            f"- **Random Seed:** `{RANDOM_SEED}`",
            f"- **Bundle Path:** `models/banksim.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
            f"- **Selected Threshold (Validation F1-optimal):** `{threshold:.6f}`",
            "",
            "## Split & Leakage Controls",
            f"- **Time Split on `step` (0–179):** Train `step <= {TRAIN_MAX_STEP}` ({len(train_df):,} rows), Validation `{TRAIN_MAX_STEP + 1}..{VAL_MAX_STEP}` ({len(val_df):,} rows), Test `> {VAL_MAX_STEP}` ({len(test_df):,} rows).",
            "- **Dropped Columns:** Constant `zipcodeOri`, `zipMerchant`; target `fraud` excluded from features; `bsNET140513_032310.csv` not merged.",
            "- **Past-Only Features:** All customer, merchant, pair, and category aggregates use strictly `step < current_step`.",
            "",
            f"## Features ({len(features)})",
            ", ".join(f"`{f}`" for f in features),
            "",
            "## Evaluation Metrics",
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
            "- Synthetic payment simulator data; does not represent small-business general ledgers or accounting ERP entries.",
            "- Threshold and calibrator were fit on validation steps `108..143`; concept drift on real-world merchants requires re-calibration.",
        ]
    )
    card_path.write_text(card_text, encoding="utf-8")

    print(f"=== Step 7 Finalize ({winner_name} + IsotonicRegression) ===")
    print(f"Selected Threshold (Validation): {threshold:.6f}")
    print(
        f"Validation (calibrated) -> PR-AUC: {val_metrics['pr_auc']:.6f} | "
        f"Precision: {val_metrics['precision']:.6f} | Recall: {val_metrics['recall']:.6f} | F1: {val_metrics['f1']:.6f}"
    )
    print(
        f"Test (evaluated ONCE)   -> PR-AUC: {test_metrics['pr_auc']:.6f} | "
        f"Precision: {test_metrics['precision']:.6f} | Recall: {test_metrics['recall']:.6f} | F1: {test_metrics['f1']:.6f}"
    )
    print(f"Test Confusion Matrix: TN={test_cm[0, 0]:,} FP={test_cm[0, 1]:,} FN={test_cm[1, 0]:,} TP={test_cm[1, 1]:,}")
    print(f"Saved bundle to {bundle_path.relative_to(ROOT)} and model card to {card_path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BankSim training pipeline")
    parser.add_argument("--step", type=int, default=3, choices=[3, 4, 5, 6, 7], help="Pipeline step to run")
    args = parser.parse_args()
    if args.step == 3:
        run_step3_baseline()
    elif args.step == 4:
        run_step4_compare()
    elif args.step == 5:
        run_step5_improve()
    elif args.step == 6:
        run_step6_challenge()
    elif args.step == 7:
        run_step7_finalize()


if __name__ == "__main__":
    main()
