"""PaySim fraud detection training pipeline (Step 9, Order 1: Steps 3-7).

Strictly drops `isFlaggedFraud` and the four balance columns (`oldbalanceOrg`,
`newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) per AGENTS.md.
Uses past-step-only (`step < current_step`) behavioral features, time split
on `step`, Optuna tuning on validation, skeptical ablation check, isotonic
calibration, and one-time test evaluation.
"""

from __future__ import annotations

import argparse
import json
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

DATA_PATH = ROOT / "data" / "Paysim Simulator" / "PS_20174392719_1491204439457_log.csv"
TARGET_COL = "isFraud"
FORBIDDEN_COLS = {
    "isFlaggedFraud",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
}

# Time split boundaries on `step` (1..743): ~60% train, ~20% val, ~20% test
TRAIN_MAX_STEP = 281
VAL_MAX_STEP = 355

BASE_NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "step_hour",
    "step_day",
    "is_transfer_or_cashout",
    "dest_is_merchant",
    "orig_past_tx_count",
    "orig_past_mean_amount",
    "orig_amount_to_past_mean",
    "orig_steps_since_last",
    "dest_past_tx_count",
    "dest_past_mean_amount",
    "dest_amount_to_past_mean",
    "dest_steps_since_last",
]
CATEGORICAL_FEATURES = ["type"]
BASE_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES

CANDIDATE_FEATURE_GROUPS = {
    "type_amount_context": ["type_past_mean_amount", "amount_to_type_past_mean"],
    "entity_max_amount": ["orig_past_max_amount", "dest_past_max_amount", "dest_amount_to_past_max"],
    "pair_history": ["orig_dest_past_tx_count"],
}


def load_paysim_raw(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load PaySim read-only, dropping isFlaggedFraud and the four balance columns."""
    allowed_cols = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]
    df = pd.read_csv(
        csv_path,
        usecols=allowed_cols,
        dtype={"step": "int32", "amount": "float32", "isFraud": "int8"},
    )
    for col in FORBIDDEN_COLS:
        assert col not in df.columns, f"Forbidden leakage column present: {col}"
    return df


def _past_step_stats_int(
    df: pd.DataFrame,
    group_cols: list[str],
    prefix: str,
    include_max: bool = False,
) -> pd.DataFrame:
    """Vectorized strictly past-step (step < current_step) stats without Python lambda loops."""
    agg = (
        df.groupby(group_cols + ["step"], sort=True, as_index=False)["amount"]
        .agg(_step_cnt="count", _step_sum="sum", _step_max="max")
        .sort_values(group_cols + ["step"], kind="mergesort")
        .reset_index(drop=True)
    )
    grouped = agg.groupby(group_cols, sort=False)
    past_cnt = (grouped["_step_cnt"].cumsum() - agg["_step_cnt"]).astype(np.int32)
    past_sum = (grouped["_step_sum"].cumsum() - agg["_step_sum"]).astype(np.float64)

    agg[f"{prefix}_past_tx_count"] = past_cnt
    agg[f"{prefix}_past_mean_amount"] = np.where(past_cnt > 0, past_sum / np.maximum(past_cnt, 1), 0.0).astype(np.float32)

    keep_cols = group_cols + ["step", f"{prefix}_past_tx_count", f"{prefix}_past_mean_amount"]
    if include_max:
        cum_max = grouped["_step_max"].cummax()
        same_grp = agg[group_cols[0]].eq(agg[group_cols[0]].shift(1))
        for col in group_cols[1:]:
            same_grp = same_grp & agg[col].eq(agg[col].shift(1))
        agg[f"{prefix}_past_max_amount"] = np.where(same_grp, cum_max.shift(1), 0.0).astype(np.float32)
        keep_cols.append(f"{prefix}_past_max_amount")
    return agg[keep_cols]


def _steps_since_last(df: pd.DataFrame, id_col: str, out_col: str) -> pd.DataFrame:
    uniq = (
        df[[id_col, "step"]]
        .drop_duplicates()
        .sort_values([id_col, "step"], kind="mergesort")
        .reset_index(drop=True)
    )
    same = uniq[id_col].eq(uniq[id_col].shift(1))
    diff_vals = (uniq["step"] - uniq["step"].shift(1)).to_numpy(dtype=np.float32)
    uniq[out_col] = np.where(same, diff_vals, -1.0).astype(np.float32)
    return uniq


def build_paysim_features(df: pd.DataFrame, include_extended: bool = True) -> pd.DataFrame:
    """Build strictly past-only behavioral features from PaySim without balances or isFlaggedFraud."""
    for col in FORBIDDEN_COLS:
        assert col not in df.columns, f"Leakage column '{col}' must not be present!"

    work = df.sort_values("step", kind="mergesort").reset_index(drop=True)
    work["orig_id"] = pd.factorize(work["nameOrig"], sort=False)[0].astype(np.int32)
    work["dest_id"] = pd.factorize(work["nameDest"], sort=False)[0].astype(np.int32)
    work["dest_is_merchant"] = work["nameDest"].astype(str).str.startswith("M").astype(np.int8)
    work = work.drop(columns=["nameOrig", "nameDest"])

    work["log_amount"] = np.log1p(np.clip(work["amount"].astype(np.float32), 0.0, None)).astype(np.float32)
    work["step_hour"] = (work["step"] % 24).astype(np.int8)
    work["step_day"] = (work["step"] // 24).astype(np.int16)
    work["is_transfer_or_cashout"] = work["type"].isin(["TRANSFER", "CASH_OUT"]).astype(np.int8)

    orig_stats = _past_step_stats_int(work, ["orig_id"], "orig", include_max=include_extended)
    dest_stats = _past_step_stats_int(work, ["dest_id"], "dest", include_max=include_extended)
    orig_steps = _steps_since_last(work, "orig_id", "orig_steps_since_last")
    dest_steps = _steps_since_last(work, "dest_id", "dest_steps_since_last")

    work = work.merge(orig_stats, on=["orig_id", "step"], how="left")
    work = work.merge(dest_stats, on=["dest_id", "step"], how="left")
    work = work.merge(orig_steps, on=["orig_id", "step"], how="left")
    work = work.merge(dest_steps, on=["dest_id", "step"], how="left")

    work["orig_amount_to_past_mean"] = np.where(
        work["orig_past_mean_amount"] > 0,
        work["amount"] / work["orig_past_mean_amount"],
        1.0,
    ).astype(np.float32)
    work["dest_amount_to_past_mean"] = np.where(
        work["dest_past_mean_amount"] > 0,
        work["amount"] / work["dest_past_mean_amount"],
        1.0,
    ).astype(np.float32)

    if include_extended:
        type_stats = _past_step_stats_int(work, ["type"], "type", include_max=False)
        pair_stats = _past_step_stats_int(work, ["orig_id", "dest_id"], "orig_dest", include_max=False)
        work = work.merge(type_stats[["type", "step", "type_past_mean_amount"]], on=["type", "step"], how="left")
        work = work.merge(
            pair_stats[["orig_id", "dest_id", "step", "orig_dest_past_tx_count"]],
            on=["orig_id", "dest_id", "step"],
            how="left",
        )
        work["amount_to_type_past_mean"] = np.where(
            work["type_past_mean_amount"] > 0,
            work["amount"] / work["type_past_mean_amount"],
            1.0,
        ).astype(np.float32)
        work["dest_amount_to_past_max"] = np.where(
            work["dest_past_max_amount"] > 0,
            work["amount"] / work["dest_past_max_amount"],
            1.0,
        ).astype(np.float32)

    return work


def time_split_paysim(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["step"] <= TRAIN_MAX_STEP]
    val_df = df[(df["step"] > TRAIN_MAX_STEP) & (df["step"] <= VAL_MAX_STEP)]
    test_df = df[df["step"] > VAL_MAX_STEP]
    return train_df, val_df, test_df


def build_paysim_preprocessor(feature_cols: list[str], scale_numeric: bool = False) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_FEATURES]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(transformers=transformers)


def run_paysim_pipeline(start_step: int = 3) -> None:
    raw_df = load_paysim_raw()
    featured_df = build_paysim_features(raw_df, include_extended=True)
    train_df, val_df, test_df = time_split_paysim(featured_df)

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    scale_pos_weight = int((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))

    print(
        f"=== PaySim Pipeline ({len(raw_df):,} rows) ===\n"
        f"Time Split -> Train (step<=281): {len(train_df):,} ({int(y_train.sum()):,} fraud) | "
        f"Val (282..355): {len(val_df):,} ({int(y_val.sum()):,} fraud) | "
        f"Test (>355): {len(test_df):,} ({int(y_test.sum()):,} fraud)"
    )

    if start_step <= 3:
        # Step 3: Baseline Logistic Regression
        lr_pipe = Pipeline(
            [
                ("preprocess", build_paysim_preprocessor(BASE_FEATURES, scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_SEED)),
            ]
        )
        lr_pipe.fit(train_df[BASE_FEATURES], y_train)
        lr_metrics = compute_metrics(y_val, lr_pipe.predict_proba(val_df[BASE_FEATURES])[:, 1], threshold=0.5)
        log_experiment("paysim", "step3_baseline", "LogisticRegression(balanced)", "validation", lr_metrics, 0.5, "14 past-only features; dropped isFlaggedFraud & 4 balances")
        print(f"\n[Step 3] Baseline LR Val -> PR-AUC={lr_metrics['pr_auc']:.6f}, P={lr_metrics['precision']:.6f}, R={lr_metrics['recall']:.6f}, F1={lr_metrics['f1']:.6f}")

    if start_step <= 4:
        # Step 4: Compare XGBoost, LightGBM, CatBoost, RandomForest
        prep4 = build_paysim_preprocessor(BASE_FEATURES)
        X_tr4 = prep4.fit_transform(train_df[BASE_FEATURES]).astype(np.float32)
        X_va4 = prep4.transform(val_df[BASE_FEATURES]).astype(np.float32)

        xgb_m = xgb.XGBClassifier(
            n_estimators=600, learning_rate=0.06, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr", early_stopping_rounds=35,
            tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1,
        )
        xgb_m.fit(X_tr4, y_train, eval_set=[(X_va4, y_val)], verbose=False)
        xgb_metrics = compute_metrics(y_val, xgb_m.predict_proba(X_va4)[:, 1], 0.5)

        lgb_m = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.06, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", metric="average_precision", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
        )
        lgb_m.fit(X_tr4, y_train, eval_X=X_va4, eval_y=y_val, callbacks=[lgb.early_stopping(35, verbose=False)])
        lgb_metrics = compute_metrics(y_val, lgb_m.predict_proba(X_va4)[:, 1], 0.5)

        cb_m = CatBoostClassifier(
            iterations=500, learning_rate=0.06, depth=6, auto_class_weights="Balanced",
            eval_metric="PRAUC", early_stopping_rounds=35, random_seed=RANDOM_SEED, thread_count=-1, verbose=False,
        )
        cb_m.fit(X_tr4, y_train, eval_set=(X_va4, y_val), use_best_model=True)
        cb_metrics = compute_metrics(y_val, cb_m.predict_proba(X_va4)[:, 1], 0.5)

        rf_m = RandomForestClassifier(
            n_estimators=120, max_depth=14, min_samples_leaf=10, max_samples=400_000,
            class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=-1,
        )
        rf_m.fit(X_tr4, y_train)
        rf_metrics = compute_metrics(y_val, rf_m.predict_proba(X_va4)[:, 1], 0.5)

        step4_results = sorted(
            [("XGBoost", xgb_metrics), ("LightGBM", lgb_metrics), ("CatBoost", cb_metrics), ("RandomForest", rf_metrics)],
            key=lambda r: r[1]["pr_auc"],
            reverse=True,
        )
        print("\n[Step 4] Validation Comparison:")
        print(f"{'Model':<15} | {'PR-AUC':>9} | {'Precision':>9} | {'Recall':>9} | {'F1':>9}")
        print("-" * 62)
        for name, m in step4_results:
            log_experiment("paysim", "step4_compare", name, "validation", m, 0.5, f"{len(BASE_FEATURES)} base features")
            print(f"{name:<15} | {m['pr_auc']:>9.6f} | {m['precision']:>9.6f} | {m['recall']:>9.6f} | {m['f1']:>9.6f}")
        best_two = [step4_results[0][0], step4_results[1][0]]
    else:
        best_two = ["XGBoost", "LightGBM"]

    step5_best_path = RESULTS_DIR / "paysim_step5_best.json"
    if start_step <= 5:
        # Step 5: Feature selection on validation + Optuna 50 trials on best two
        def eval_xgb_cols(cols: list[str]) -> float:
            p = build_paysim_preprocessor(cols)
            Xt = p.fit_transform(train_df[cols]).astype(np.float32)
            Xv = p.transform(val_df[cols]).astype(np.float32)
            m = xgb.XGBClassifier(
                n_estimators=450, learning_rate=0.06, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight, eval_metric="logloss", early_stopping_rounds=25,
                tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1,
            )
            m.fit(Xt, y_train, eval_set=[(Xv, y_val)], verbose=False)
            return float(average_precision_score(y_val, m.predict_proba(Xv)[:, 1]))

        current_features = list(BASE_FEATURES)
        best_feat_pr = eval_xgb_cols(current_features)
        print(f"\n[Step 5] Feature Ablation Baseline Val PR-AUC = {best_feat_pr:.6f}")
        for gname, gcols in CANDIDATE_FEATURE_GROUPS.items():
            cand_pr = eval_xgb_cols(current_features + gcols)
            keep = cand_pr > best_feat_pr
            print(f"  + {gname}: Val PR-AUC={cand_pr:.6f} ({cand_pr - best_feat_pr:+.6f}) -> {'KEEP' if keep else 'DROP'}")
            if keep:
                current_features = current_features + gcols
                best_feat_pr = cand_pr

        prep = build_paysim_preprocessor(current_features)
        X_tr = prep.fit_transform(train_df[current_features]).astype(np.float32)
        X_va = prep.transform(val_df[current_features]).astype(np.float32)

        tuned = []

        for mname in best_two:
            def make_obj(name: str):
                def objective(trial: optuna.Trial) -> float:
                    if name == "XGBoost":
                        m = xgb.XGBClassifier(
                            n_estimators=450,
                            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
                            max_depth=trial.suggest_int("max_depth", 3, 8),
                            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
                            subsample=trial.suggest_float("subsample", 0.6, 1.0),
                            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
                            scale_pos_weight=scale_pos_weight, eval_metric="logloss", early_stopping_rounds=25,
                            tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1,
                        )
                        m.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
                    elif name == "LightGBM":
                        m = lgb.LGBMClassifier(
                            n_estimators=450,
                            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
                            num_leaves=trial.suggest_int("num_leaves", 15, 95),
                            max_depth=trial.suggest_int("max_depth", 4, 10),
                            min_child_samples=trial.suggest_int("min_child_samples", 20, 200),
                            subsample=trial.suggest_float("subsample", 0.6, 1.0),
                            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
                            class_weight="balanced", metric="binary_logloss",
                            random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
                        )
                        m.fit(X_tr, y_train, eval_X=X_va, eval_y=y_val, callbacks=[lgb.early_stopping(25, verbose=False)])
                    else:
                        m = CatBoostClassifier(
                            iterations=300,
                            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
                            depth=trial.suggest_int("depth", 4, 7),
                            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
                            subsample=trial.suggest_float("subsample", 0.6, 1.0),
                            border_count=64,
                            auto_class_weights="Balanced", eval_metric="Logloss", early_stopping_rounds=25,
                            random_seed=RANDOM_SEED, thread_count=-1, verbose=False,
                        )
                        m.fit(X_tr, y_train, eval_set=(X_va, y_val), use_best_model=True)
                    return float(average_precision_score(y_val, m.predict_proba(X_va)[:, 1]))
                return objective

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
            study.optimize(make_obj(mname), n_trials=50)
            tuned.append((mname, study.best_value, study.best_params))
            print(f"  [Step 5 Optuna-50] {mname}: best Val PR-AUC={study.best_value:.6f} | params={study.best_params}")

        tuned.sort(key=lambda x: x[1], reverse=True)
        winner_name, _, winner_params = tuned[0]
        step5_best_path.write_text(
            json.dumps(
                {"winner_name": winner_name, "winner_params": winner_params, "features": current_features},
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        saved = json.loads(step5_best_path.read_text(encoding="utf-8"))
        winner_name = saved["winner_name"]
        winner_params = saved["winner_params"]
        current_features = saved["features"]
        prep = build_paysim_preprocessor(current_features)
        X_tr = prep.fit_transform(train_df[current_features]).astype(np.float32)
        X_va = prep.transform(val_df[current_features]).astype(np.float32)

    def fit_winner(Xt, yt, Xv, yv):
        if winner_name == "XGBoost":
            m = xgb.XGBClassifier(
                n_estimators=450, **winner_params, scale_pos_weight=scale_pos_weight,
                eval_metric="logloss", early_stopping_rounds=25, tree_method="hist",
                random_state=RANDOM_SEED, n_jobs=-1,
            )
            m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
            return m
        if winner_name == "LightGBM":
            m = lgb.LGBMClassifier(
                n_estimators=450, **winner_params, class_weight="balanced",
                metric="binary_logloss", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
            )
            m.fit(Xt, yt, eval_X=Xv, eval_y=yv, callbacks=[lgb.early_stopping(25, verbose=False)])
            return m
        m = CatBoostClassifier(
            iterations=300, **winner_params, auto_class_weights="Balanced",
            eval_metric="Logloss", early_stopping_rounds=25, border_count=64, random_seed=RANDOM_SEED, thread_count=-1, verbose=False,
        )
        m.fit(Xt, yt, eval_set=(Xv, yv), use_best_model=True)
        return m

    win_model = fit_winner(X_tr, y_train, X_va, y_val)
    win_val_prob = win_model.predict_proba(X_va)[:, 1]
    win_val_metrics = compute_metrics(y_val, win_val_prob, 0.5)
    log_experiment("paysim", "step5_optuna_50", f"{winner_name}(Optuna-50)", "validation", win_val_metrics, 0.5, f"params={winner_params}")

    # Step 6: Skeptical challenge & leave-one-feature-out ablation
    train_pr = float(average_precision_score(y_train, win_model.predict_proba(X_tr)[:, 1]))
    val_pr = win_val_metrics["pr_auc"]
    print(f"\n[Step 6] Skeptical Review ({winner_name}): Train PR-AUC={train_pr:.6f} | Val PR-AUC={val_pr:.6f} | Gap={train_pr - val_pr:+.6f}")
    if val_pr >= 0.99:
        print("  WARNING: Val PR-AUC >= 0.99; inspect for leakage!")
    else:
        print("  PR-AUC < 0.99; consistent with legitimate past-only signal after dropping isFlaggedFraud & 4 balances.")

    t_names = list(prep.get_feature_names_out())
    imps = win_model.get_feature_importance() if winner_name == "CatBoost" else win_model.feature_importances_
    raw_imp = {f: 0.0 for f in current_features}
    for tn, imp in zip(t_names, imps):
        clean_tn = tn.split("__", 1)[-1]
        matched = next((f for f in current_features if clean_tn == f or clean_tn.startswith(f"{f}_")), None)
        if matched:
            raw_imp[matched] += float(imp)
    top_feats = [f for f, _ in sorted(raw_imp.items(), key=lambda x: x[1], reverse=True)[:6]]
    for feat in top_feats:
        sub_cols = [c for c in current_features if c != feat]
        sp = build_paysim_preprocessor(sub_cols)
        Xt_s = sp.fit_transform(train_df[sub_cols]).astype(np.float32)
        Xv_s = sp.transform(val_df[sub_cols]).astype(np.float32)
        sm = fit_winner(Xt_s, y_train, Xv_s, y_val)
        spr = float(average_precision_score(y_val, sm.predict_proba(Xv_s)[:, 1]))
        print(f"  - drop {feat:<26}: Val PR-AUC={spr:.6f} ({spr - val_pr:+.6f})")

    # Step 7: Calibrate on validation, pick threshold, evaluate test ONCE
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(win_val_prob, y_val)
    val_cal = calibrator.predict(win_val_prob)
    threshold = select_best_f1_threshold(y_val, val_cal)
    val_final_metrics = compute_metrics(y_val, val_cal, threshold)

    model_pipeline = Pipeline([("preprocess", prep), ("clf", win_model)])
    test_raw = model_pipeline.predict_proba(test_df[current_features])[:, 1]
    test_cal = calibrator.predict(test_raw)
    test_metrics = compute_metrics(y_test, test_cal, threshold)
    test_cm = confusion_matrix(y_test, (test_cal >= threshold).astype(int))

    log_experiment("paysim", "step7_final_val", f"{winner_name}+Isotonic", "validation", val_final_metrics, threshold, "calibrated on validation")
    log_experiment("paysim", "step7_final_test", f"{winner_name}+Isotonic", "test", test_metrics, threshold, "evaluated test once")

    bundle_path = MODELS_DIR / "paysim.joblib"
    joblib.dump(
        {
            "model": model_pipeline,
            "calibrator": calibrator,
            "threshold": float(threshold),
            "features": list(current_features),
        },
        bundle_path,
    )

    card_path = RESULTS_DIR / "model_card_paysim.md"
    card_path.write_text(
        "\n".join(
            [
                "# Model Card: PaySim Fraud Detection Model",
                "",
                "## Overview",
                f"- **Dataset:** `data/Paysim Simulator/PS_20174392719_1491204439457_log.csv` ({len(raw_df):,} rows, 0.1291% fraud)",
                f"- **Winning Model:** `{winner_name}` + `IsotonicRegression` calibrator",
                f"- **Random Seed:** `{RANDOM_SEED}`",
                "- **Bundle Path:** `models/paysim.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
                f"- **Selected Threshold (Validation F1-optimal):** `{threshold:.6f}`",
                "",
                "## Split & Leakage Controls",
                f"- **Time Split on `step` (1–743):** Train `<= {TRAIN_MAX_STEP}` ({len(train_df):,} rows), Validation `{TRAIN_MAX_STEP + 1}..{VAL_MAX_STEP}` ({len(val_df):,} rows), Test `> {VAL_MAX_STEP}` ({len(test_df):,} rows).",
                "- **Dropped Leakage Columns (AGENTS.md):** `isFlaggedFraud`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`.",
                "- **Past-Only Features:** Strictly `step < current_step` origin/destination/type behavioral stats.",
                "",
                f"## Features ({len(current_features)})",
                ", ".join(f"`{f}`" for f in current_features),
                "",
                "## Evaluation Metrics",
                "",
                "| Split | PR-AUC | Precision | Recall | F1 | Threshold |",
                "|---|---|---|---|---|---|",
                f"| Validation (calibrated) | {val_final_metrics['pr_auc']:.6f} | {val_final_metrics['precision']:.6f} | {val_final_metrics['recall']:.6f} | {val_final_metrics['f1']:.6f} | {threshold:.4f} |",
                f"| Test (evaluated once) | {test_metrics['pr_auc']:.6f} | {test_metrics['precision']:.6f} | {test_metrics['recall']:.6f} | {test_metrics['f1']:.6f} | {threshold:.4f} |",
                "",
                "### Test Confusion Matrix",
                f"- TN: {int(test_cm[0, 0]):,} | FP: {int(test_cm[0, 1]):,}",
                f"- FN: {int(test_cm[1, 0]):,} | TP: {int(test_cm[1, 1]):,}",
                "",
                "## Limitations",
                "- Synthetic mobile money simulator; fraud prevalence shifts across later steps (`0.06%` val vs `0.34%` test), lowering precision when applying a static validation threshold.",
                "- Without the balance columns, PaySim exposes limited transaction attributes (`step`, `type`, `amount`, `nameOrig`, `nameDest`).",
            ]
        ),
        encoding="utf-8",
    )

    print(f"\n[Step 7] Final PaySim ({winner_name} + Isotonic) | threshold={threshold:.6f}")
    print(f"  Val  -> PR-AUC={val_final_metrics['pr_auc']:.6f}, P={val_final_metrics['precision']:.6f}, R={val_final_metrics['recall']:.6f}, F1={val_final_metrics['f1']:.6f}")
    print(f"  Test -> PR-AUC={test_metrics['pr_auc']:.6f}, P={test_metrics['precision']:.6f}, R={test_metrics['recall']:.6f}, F1={test_metrics['f1']:.6f}")
    print(f"  Test CM: TN={test_cm[0, 0]:,} FP={test_cm[0, 1]:,} FN={test_cm[1, 0]:,} TP={test_cm[1, 1]:,}")
    print(f"Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-step", type=int, default=3, choices=[3, 5, 6])
    args = parser.parse_args()
    run_paysim_pipeline(start_step=args.start_step)
