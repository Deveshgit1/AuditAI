"""IEEE-CIS Fraud Detection training pipeline (Step 9, Order 3: Steps 3-7).

Large-dataset imbalance benchmark with strict memory reduction (`float32` / `int32`
downcasting, dropping >75%-missing V-columns, OrdinalEncoder for high-cardinality
categoricals), strict `TransactionDT` time split, `TransactionID` exclusion,
strictly past-only (`TransactionDT < current`) card/email features, Optuna tuning,
ablation check, isotonic calibration, and one-time test evaluation.
"""

from __future__ import annotations

import gc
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
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.train_banksim import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    compute_metrics,
    log_experiment,
    select_best_f1_threshold,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

TX_PATH = ROOT / "data" / "IEEE-CIS FRAUD DETECTION" / "train_transaction.csv"
ID_PATH = ROOT / "data" / "IEEE-CIS FRAUD DETECTION" / "train_identity.csv"
TARGET_COL = "isFraud"

# Time split boundaries on TransactionDT (60% train / 20% val / 20% test)
TRAIN_MAX_DT = 8_745_782
VAL_MAX_DT = 12_192_853

CANDIDATE_FEATURE_GROUPS = {
    "card1_addr1_pair": ["card1_addr1_past_tx_count"],
    "email_past_stats": ["email_past_tx_count", "email_past_mean_amt", "amt_to_email_past_mean"],
}


def _downcast_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory usage by downcasting float64 -> float32 and int64 -> int32."""
    for col in df.columns:
        if col in {TARGET_COL, "TransactionDT", "TransactionID"}:
            continue
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = df[col].astype(np.int32)
    return df


def load_ieee_raw() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load IEEE-CIS train_transaction + train_identity with low memory footprint."""
    # Inspect header + null rates on a sample/full usecols pass to drop >75%-null V-columns cleanly
    header_tx = pd.read_csv(TX_PATH, nrows=0).columns.tolist()
    non_v_cols = [c for c in header_tx if not c.startswith("V")]
    v_cols = [c for c in header_tx if c.startswith("V")]

    # Compute missingness on V-columns in chunks to avoid loading all 339 float64 columns at once
    v_null_counts = pd.Series(0, index=v_cols, dtype="int64")
    total_rows = 0
    for ch in pd.read_csv(TX_PATH, usecols=v_cols, chunksize=200_000, dtype="float32"):
        total_rows += len(ch)
        v_null_counts = v_null_counts.add(ch.isna().sum(), fill_value=0)
    kept_v_cols = [c for c in v_cols if (v_null_counts[c] / max(total_rows, 1)) <= 0.65]
    # Keep up to 80 most populated V-columns to preserve tight memory bounds
    kept_v_cols = sorted(kept_v_cols, key=lambda c: v_null_counts[c])[:80]

    use_tx_cols = non_v_cols + kept_v_cols
    dtype_map = {c: "float32" for c in kept_v_cols}
    dtype_map.update({"TransactionID": "int32", "isFraud": "int8", "TransactionDT": "int32", "TransactionAmt": "float32"})

    tx_df = pd.read_csv(TX_PATH, usecols=use_tx_cols, dtype=dtype_map, low_memory=False)
    id_df = pd.read_csv(ID_PATH, low_memory=False)
    id_df["TransactionID"] = id_df["TransactionID"].astype(np.int32)

    df = tx_df.merge(id_df, on="TransactionID", how="left")
    del tx_df, id_df
    gc.collect()

    # Never use TransactionID as a feature (monotonic with split & time)
    df = df.drop(columns=["TransactionID"])
    df = _downcast_frame(df)
    return df, non_v_cols, kept_v_cols


def _past_dt_stats(df: pd.DataFrame, group_cols: list[str], prefix: str) -> pd.DataFrame:
    """Strictly causal (TransactionDT < current) entity count and mean TransactionAmt."""
    valid = df[group_cols + ["TransactionDT", "TransactionAmt"]].copy()
    for c in group_cols:
        valid[c] = valid[c].fillna("__MISSING__").astype(str)
    agg = (
        valid.groupby(group_cols + ["TransactionDT"], sort=True, as_index=False)["TransactionAmt"]
        .agg(_dt_cnt="count", _dt_sum="sum")
        .sort_values(group_cols + ["TransactionDT"], kind="mergesort")
    )
    grp = agg.groupby(group_cols, sort=False)
    past_cnt = (grp["_dt_cnt"].cumsum() - agg["_dt_cnt"]).astype(np.int32)
    past_sum = (grp["_dt_sum"].cumsum() - agg["_dt_sum"]).astype(np.float64)
    agg[f"{prefix}_past_tx_count"] = past_cnt
    agg[f"{prefix}_past_mean_amt"] = np.where(past_cnt > 0, past_sum / np.maximum(past_cnt, 1), 0.0).astype(np.float32)
    return agg[group_cols + ["TransactionDT", f"{prefix}_past_tx_count", f"{prefix}_past_mean_amt"]]


def build_ieee_features(df: pd.DataFrame, include_extended: bool = True) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build strictly past-only behavioral features sorted chronologically by TransactionDT."""
    work = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    card1_key = work["card1"].fillna(-1).astype(int).astype(str)

    # Batch engineered scalar columns to prevent BlockManager fragmentation on wide IEEE tables.
    base_extra = pd.DataFrame(
        {
            "log_TransactionAmt": np.log1p(np.clip(work["TransactionAmt"], 0.0, None)).astype(np.float32),
            "amt_decimal": (work["TransactionAmt"] - np.floor(work["TransactionAmt"])).astype(np.float32),
            "dt_hour": ((work["TransactionDT"] // 3600) % 24).astype(np.int8),
            "dt_day": (work["TransactionDT"] // 86400).astype(np.int16),
            "_card1_key": card1_key,
        },
        index=work.index,
    )
    work = pd.concat([work, base_extra], axis=1)

    # Strictly past-only card1 history
    c1_agg = _past_dt_stats(
        pd.DataFrame({"card1_key": card1_key, "TransactionDT": work["TransactionDT"], "TransactionAmt": work["TransactionAmt"]}),
        ["card1_key"],
        "card1",
    )
    c1_steps = (
        work[["_card1_key", "TransactionDT"]]
        .drop_duplicates()
        .sort_values(["_card1_key", "TransactionDT"], kind="mergesort")
    )
    c1_steps["card1_dt_since_last"] = c1_steps.groupby("_card1_key", sort=False)["TransactionDT"].diff().fillna(-1.0).astype(np.float32)

    work = work.merge(c1_agg.rename(columns={"card1_key": "_card1_key"}), on=["_card1_key", "TransactionDT"], how="left")
    work = work.merge(c1_steps, on=["_card1_key", "TransactionDT"], how="left")
    card1_ratio = pd.DataFrame(
        {
            "card1_amt_to_past_mean": np.where(
                work["card1_past_mean_amt"] > 0,
                work["TransactionAmt"] / work["card1_past_mean_amt"],
                1.0,
            ).astype(np.float32)
        },
        index=work.index,
    )
    work = pd.concat([work, card1_ratio], axis=1)

    if include_extended:
        c1_a1_key = work["_card1_key"] + "_" + work["addr1"].fillna(-1).astype(int).astype(str)
        email_key = work["P_emaildomain"].fillna("__MISSING__").astype(str)
        work = pd.concat(
            [work, pd.DataFrame({"_c1_a1_key": c1_a1_key, "_email_key": email_key}, index=work.index)],
            axis=1,
        )
        pair_agg = _past_dt_stats(
            pd.DataFrame({"c1a1": c1_a1_key, "TransactionDT": work["TransactionDT"], "TransactionAmt": work["TransactionAmt"]}),
            ["c1a1"],
            "card1_addr1",
        )
        work = work.merge(
            pair_agg[["c1a1", "TransactionDT", "card1_addr1_past_tx_count"]].rename(columns={"c1a1": "_c1_a1_key"}),
            on=["_c1_a1_key", "TransactionDT"],
            how="left",
        )

        em_agg = _past_dt_stats(
            pd.DataFrame({"ekey": email_key, "TransactionDT": work["TransactionDT"], "TransactionAmt": work["TransactionAmt"]}),
            ["ekey"],
            "email",
        )
        work = work.merge(em_agg.rename(columns={"ekey": "_email_key"}), on=["_email_key", "TransactionDT"], how="left")
        email_ratio = pd.DataFrame(
            {
                "amt_to_email_past_mean": np.where(
                    work["email_past_mean_amt"] > 0,
                    work["TransactionAmt"] / work["email_past_mean_amt"],
                    1.0,
                ).astype(np.float32)
            },
            index=work.index,
        )
        work = pd.concat([work, email_ratio], axis=1).drop(columns=["_c1_a1_key", "_email_key"])

    work = work.drop(columns=["_card1_key"])

    excluded = {TARGET_COL, "TransactionDT"}
    cat_cols = [
        c for c in work.columns
        if c not in excluded and not pd.api.types.is_numeric_dtype(work[c])
    ]
    for c in cat_cols:
        work[c] = work[c].fillna("__MISSING__").astype(str)

    all_features = [c for c in work.columns if c not in excluded]
    assert TARGET_COL not in all_features
    assert "TransactionID" not in all_features
    return work, all_features, cat_cols


def time_split_ieee(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["TransactionDT"] <= TRAIN_MAX_DT]
    val_df = df[(df["TransactionDT"] > TRAIN_MAX_DT) & (df["TransactionDT"] <= VAL_MAX_DT)]
    test_df = df[df["TransactionDT"] > VAL_MAX_DT]
    return train_df, val_df, test_df


def build_ieee_preprocessor(feature_cols: list[str], cat_cols_all: list[str], scale_numeric: bool = False) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if c in cat_cols_all]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        transformers.append(
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def run_ieee_pipeline() -> None:
    raw_df, _, kept_v = load_ieee_raw()
    featured_df, all_features, cat_cols = build_ieee_features(raw_df, include_extended=True)
    del raw_df
    gc.collect()

    train_df, val_df, test_df = time_split_ieee(featured_df)
    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    scale_pos_weight = int((y_train == 0).sum()) / max(1, int((y_train == 1).sum()))

    cand_flat = {c for cols in CANDIDATE_FEATURE_GROUPS.values() for c in cols}
    base_features = [c for c in all_features if c not in cand_flat]

    print(
        f"=== IEEE-CIS Pipeline ({len(featured_df):,} rows, {len(kept_v)} kept V-cols, float32 reduced) ===\n"
        f"Time Split -> Train: {len(train_df):,} ({int(y_train.sum()):,} fraud) | "
        f"Val: {len(val_df):,} ({int(y_val.sum()):,} fraud) | "
        f"Test: {len(test_df):,} ({int(y_test.sum()):,} fraud)"
    )

    # Step 3: Baseline Logistic Regression
    lr_pipe = Pipeline(
        [
            ("preprocess", build_ieee_preprocessor(base_features, cat_cols, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=300, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    lr_pipe.fit(train_df[base_features], y_train)
    lr_metrics = compute_metrics(y_val, lr_pipe.predict_proba(val_df[base_features])[:, 1], 0.5)
    log_experiment("ieee_cis", "step3_baseline", "LogisticRegression(balanced)", "validation", lr_metrics, 0.5, f"{len(base_features)} base features; dropped TransactionID")
    print(f"\n[Step 3] Baseline LR Val -> PR-AUC={lr_metrics['pr_auc']:.6f}, P={lr_metrics['precision']:.6f}, R={lr_metrics['recall']:.6f}, F1={lr_metrics['f1']:.6f}")

    # Step 4: Compare XGBoost, LightGBM, CatBoost, RandomForest
    prep4 = build_ieee_preprocessor(base_features, cat_cols)
    X_tr4 = prep4.fit_transform(train_df[base_features]).astype(np.float32)
    X_va4 = prep4.transform(val_df[base_features]).astype(np.float32)

    xgb_m = xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr", early_stopping_rounds=40,
        tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1,
    )
    xgb_m.fit(X_tr4, y_train, eval_set=[(X_va4, y_val)], verbose=False)
    xgb_metrics = compute_metrics(y_val, xgb_m.predict_proba(X_va4)[:, 1], 0.5)

    lgb_m = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, colsample_bytree=0.7,
        class_weight="balanced", metric="average_precision", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
    )
    lgb_m.fit(X_tr4, y_train, eval_X=X_va4, eval_y=y_val, callbacks=[lgb.early_stopping(40, verbose=False)])
    lgb_metrics = compute_metrics(y_val, lgb_m.predict_proba(X_va4)[:, 1], 0.5)

    cb_m = CatBoostClassifier(
        iterations=500, learning_rate=0.06, depth=6, auto_class_weights="Balanced",
        eval_metric="PRAUC", early_stopping_rounds=35, random_seed=RANDOM_SEED, thread_count=-1, verbose=False,
    )
    cb_m.fit(X_tr4, y_train, eval_set=(X_va4, y_val), use_best_model=True)
    cb_metrics = compute_metrics(y_val, cb_m.predict_proba(X_va4)[:, 1], 0.5)

    rf_m = RandomForestClassifier(
        n_estimators=150, max_depth=14, min_samples_leaf=10, max_samples=150_000,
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
        log_experiment("ieee_cis", "step4_compare", name, "validation", m, 0.5, f"{len(base_features)} base features")
        print(f"{name:<15} | {m['pr_auc']:>9.6f} | {m['precision']:>9.6f} | {m['recall']:>9.6f} | {m['f1']:>9.6f}")

    # Step 5: Feature selection + Optuna 50 trials on best two
    def eval_lgb_cols(cols: list[str]) -> float:
        p = build_ieee_preprocessor(cols, cat_cols)
        Xt = p.fit_transform(train_df[cols]).astype(np.float32)
        Xv = p.transform(val_df[cols]).astype(np.float32)
        m = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, colsample_bytree=0.7,
            class_weight="balanced", metric="average_precision", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
        )
        m.fit(Xt, y_train, eval_X=Xv, eval_y=y_val, callbacks=[lgb.early_stopping(35, verbose=False)])
        return float(average_precision_score(y_val, m.predict_proba(Xv)[:, 1]))

    current_features = list(base_features)
    best_feat_pr = eval_lgb_cols(current_features)
    print(f"\n[Step 5] Feature Ablation Baseline Val PR-AUC = {best_feat_pr:.6f}")
    for gname, gcols in CANDIDATE_FEATURE_GROUPS.items():
        cand_pr = eval_lgb_cols(current_features + gcols)
        keep = cand_pr > best_feat_pr
        print(f"  + {gname}: Val PR-AUC={cand_pr:.6f} ({cand_pr - best_feat_pr:+.6f}) -> {'KEEP' if keep else 'DROP'}")
        if keep:
            current_features = current_features + gcols
            best_feat_pr = cand_pr

    prep = build_ieee_preprocessor(current_features, cat_cols)
    X_tr = prep.fit_transform(train_df[current_features]).astype(np.float32)
    X_va = prep.transform(val_df[current_features]).astype(np.float32)

    best_two = [step4_results[0][0], step4_results[1][0]]
    tuned = []
    for mname in best_two:
        def make_obj(name: str):
            def objective(trial: optuna.Trial) -> float:
                if name == "XGBoost":
                    m = xgb.XGBClassifier(
                        n_estimators=500,
                        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
                        max_depth=trial.suggest_int("max_depth", 4, 9),
                        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 25.0, log=True),
                        subsample=trial.suggest_float("subsample", 0.6, 1.0),
                        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 0.9),
                        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
                        scale_pos_weight=scale_pos_weight, eval_metric="logloss", early_stopping_rounds=25,
                        tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1,
                    )
                    m.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
                elif name == "LightGBM":
                    m = lgb.LGBMClassifier(
                        n_estimators=500,
                        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
                        num_leaves=trial.suggest_int("num_leaves", 24, 128),
                        max_depth=trial.suggest_int("max_depth", 5, 12),
                        min_child_samples=trial.suggest_int("min_child_samples", 20, 150),
                        subsample=trial.suggest_float("subsample", 0.6, 1.0),
                        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 0.9),
                        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
                        class_weight="balanced", metric="binary_logloss",
                        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
                    )
                    m.fit(X_tr, y_train, eval_X=X_va, eval_y=y_val, callbacks=[lgb.early_stopping(25, verbose=False)])
                else:
                    m = CatBoostClassifier(
                        iterations=350,
                        learning_rate=trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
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

    def fit_winner(Xt, yt, Xv, yv):
        if winner_name == "XGBoost":
            m = xgb.XGBClassifier(
                n_estimators=500, **winner_params, scale_pos_weight=scale_pos_weight,
                eval_metric="logloss", early_stopping_rounds=25, tree_method="hist",
                random_state=RANDOM_SEED, n_jobs=-1,
            )
            m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
            return m
        if winner_name == "LightGBM":
            m = lgb.LGBMClassifier(
                n_estimators=500, **winner_params, class_weight="balanced",
                metric="binary_logloss", random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
            )
            m.fit(Xt, yt, eval_X=Xv, eval_y=yv, callbacks=[lgb.early_stopping(25, verbose=False)])
            return m
        m = CatBoostClassifier(
            iterations=350, **winner_params, auto_class_weights="Balanced",
            eval_metric="Logloss", early_stopping_rounds=25, border_count=64, random_seed=RANDOM_SEED, thread_count=-1, verbose=False,
        )
        m.fit(Xt, yt, eval_set=(Xv, yv), use_best_model=True)
        return m

    win_model = fit_winner(X_tr, y_train, X_va, y_val)
    win_val_prob = win_model.predict_proba(X_va)[:, 1]
    win_val_metrics = compute_metrics(y_val, win_val_prob, 0.5)
    log_experiment("ieee_cis", "step5_optuna_50", f"{winner_name}(Optuna-50)", "validation", win_val_metrics, 0.5, f"params={winner_params}")

    # Step 6: Skeptical review & leave-one-feature-out ablation on top 6 features
    train_pr = float(average_precision_score(y_train, win_model.predict_proba(X_tr)[:, 1]))
    val_pr = win_val_metrics["pr_auc"]
    print(f"\n[Step 6] Skeptical Review ({winner_name}): Train PR-AUC={train_pr:.6f} | Val PR-AUC={val_pr:.6f} | Gap={train_pr - val_pr:+.6f}")

    t_names = list(prep.get_feature_names_out())
    imps = win_model.get_feature_importance() if winner_name == "CatBoost" else win_model.feature_importances_
    raw_imp = {f: 0.0 for f in current_features}
    for tn, imp in zip(t_names, imps):
        clean_tn = tn.split("__", 1)[-1]
        if clean_tn in raw_imp:
            raw_imp[clean_tn] += float(imp)
    top_feats = [f for f, _ in sorted(raw_imp.items(), key=lambda x: x[1], reverse=True)[:6]]
    for feat in top_feats:
        sub_cols = [c for c in current_features if c != feat]
        sp = build_ieee_preprocessor(sub_cols, cat_cols)
        Xt_s = sp.fit_transform(train_df[sub_cols]).astype(np.float32)
        Xv_s = sp.transform(val_df[sub_cols]).astype(np.float32)
        sm = fit_winner(Xt_s, y_train, Xv_s, y_val)
        spr = float(average_precision_score(y_val, sm.predict_proba(Xv_s)[:, 1]))
        print(f"  - drop {feat:<24}: Val PR-AUC={spr:.6f} ({spr - val_pr:+.6f})")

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

    log_experiment("ieee_cis", "step7_final_val", f"{winner_name}+Isotonic", "validation", val_final_metrics, threshold, "calibrated on validation")
    log_experiment("ieee_cis", "step7_final_test", f"{winner_name}+Isotonic", "test", test_metrics, threshold, "evaluated test once")

    bundle_path = MODELS_DIR / "ieee_cis.joblib"
    joblib.dump(
        {
            "model": model_pipeline,
            "calibrator": calibrator,
            "threshold": float(threshold),
            "features": list(current_features),
        },
        bundle_path,
    )

    card_path = RESULTS_DIR / "model_card_ieee_cis.md"
    card_path.write_text(
        "\n".join(
            [
                "# Model Card: IEEE-CIS Fraud Detection (Imbalance Benchmark)",
                "",
                "## Overview",
                f"- **Dataset:** `data/IEEE-CIS FRAUD DETECTION/train_transaction.csv` + `train_identity.csv` ({len(featured_df):,} rows, 3.4990% fraud)",
                f"- **Winning Model:** `{winner_name}` + `IsotonicRegression` calibrator",
                f"- **Random Seed:** `{RANDOM_SEED}`",
                "- **Bundle Path:** `models/ieee_cis.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
                f"- **Selected Threshold (Validation F1-optimal):** `{threshold:.6f}`",
                "",
                "## Split, Memory & Leakage Controls",
                f"- **Time Split on `TransactionDT`:** Train `<= {TRAIN_MAX_DT:,}` ({len(train_df):,} rows), Validation `{TRAIN_MAX_DT + 1:,}..{VAL_MAX_DT:,}` ({len(val_df):,} rows), Test `> {VAL_MAX_DT:,}` ({len(test_df):,} rows).",
                "- **Memory Reduction:** Downcasted floats to `float32`, integers to `int32`, excluded >65%-missing `V`-columns (retained top 80 `V`-columns), and used `OrdinalEncoder` for categoricals.",
                "- **Leakage Controls:** Dropped `TransactionID`; `test_transaction.csv` (unlabeled Kaggle test set) is not used; past-only card/email features strictly use `TransactionDT < current`.",
                "",
                f"## Features ({len(current_features)})",
                ", ".join(f"`{f}`" for f in current_features[:35]) + (f", ... (+{len(current_features) - 35} more)" if len(current_features) > 35 else ""),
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
                "- E-commerce card-not-present benchmark dataset; not small-business bookkeeping or ERP invoices.",
                "- Many `V`-columns have high missingness and anonymized meanings.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"\n[Step 7] Final IEEE-CIS ({winner_name} + Isotonic) | threshold={threshold:.6f}")
    print(f"  Val  -> PR-AUC={val_final_metrics['pr_auc']:.6f}, P={val_final_metrics['precision']:.6f}, R={val_final_metrics['recall']:.6f}, F1={val_final_metrics['f1']:.6f}")
    print(f"  Test -> PR-AUC={test_metrics['pr_auc']:.6f}, P={test_metrics['precision']:.6f}, R={test_metrics['recall']:.6f}, F1={test_metrics['f1']:.6f}")
    print(f"  Test CM: TN={test_cm[0, 0]:,} FP={test_cm[0, 1]:,} FN={test_cm[1, 0]:,} TP={test_cm[1, 1]:,}")
    print(f"Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run_ieee_pipeline()
