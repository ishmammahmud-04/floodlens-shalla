"""
FLOODLENS v2 — Cloud AI Experimental Water-Extent Estimate (24h / 48h / 72h Rollout)

Trains a leakage-aware scikit-learn Random Forest ensemble aligning:
- Target: Historical Sentinel-1 mapped water % of Shalla Upazila
            (FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv)
- Drivers: Strictly lagged (t-1 day) Open-Meteo ERA5 rainfall + GloFAS modeled
             river discharge (m³/s) (FLOODLENS_Shalla_Hydromet_Archive.csv) +
             cyclical seasonality + lagged previous clean Sentinel-1 observation.

Scientific Guardrails:
1. Strict temporal split: Train on 2024–2025, evaluate on 2026 (zero future leakage).
2. Strict hydromet lag: Hydromet features are shifted by 1 day so same-day realized
     rainfall/discharge are never leaked into the target observation.
3. Excludes unusable (<80% coverage) and variable-pass monsoon under-detection
     artifacts from training targets so radar glitches do not corrupt the model.
4. Benchmarks honestly against a naive persistence baseline across MAE, R²,
     tier accuracy, and HIGH-water ROC-AUC.
5. Quantifies ensemble spread across all 200 decision trees (10th–90th percentile
     interval + std dev) combined with data availability and satellite staleness.
6. Note: Single model rolled forward recursively — NOT separately horizon-trained
     or validated at +24h / +48h / +72h lead times.

Usage:
    python ml_outlook.py --train
    python ml_outlook.py --predict
    python ml_outlook.py --train --predict
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

import risk_engine

HIST_CSV_DEFAULT = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
HYDROMET_CSV_DEFAULT = "FLOODLENS_Shalla_Hydromet_Archive.csv"
SNAPSHOT_JSON_DEFAULT = os.path.join("cache", "multi_source_latest.json")
MODEL_DIR = "models"
MODEL_PATH_DEFAULT = os.path.join(MODEL_DIR, "floodlens_ml_v2.joblib")
METRICS_PATH_DEFAULT = os.path.join(MODEL_DIR, "ml_metrics.json")
OUTLOOK_JSON_DEFAULT = os.path.join("cache", "ml_outlook_latest.json")

HYDROMET_FEATURE_COLS = [
    "rainfall_mm",
    "rain_3d_mm",
    "rain_7d_mm",
    "rain_14d_mm",
    "river_discharge_m3s",
    "discharge_3d_avg_m3s",
    "discharge_7d_avg_m3s",
    "discharge_change_3d_m3s",
]

FEATURE_COLS = [
    "rainfall_mm",
    "rain_3d_mm",
    "rain_7d_mm",
    "rain_14d_mm",
    "river_discharge_m3s",
    "discharge_3d_avg_m3s",
    "discharge_7d_avg_m3s",
    "discharge_change_3d_m3s",
    "sin_doy",
    "cos_doy",
    "prev_water_pct",
    "days_since_prev_pass",
]

FEATURE_LABELS = {
    "rainfall_mm": "Prior-Day Rainfall (mm)",
    "rain_3d_mm": "Prior 3-Day Cumulative Rainfall (mm)",
    "rain_7d_mm": "Prior 7-Day Cumulative Rainfall (mm)",
    "rain_14d_mm": "Prior 14-Day Cumulative Rainfall (mm)",
    "river_discharge_m3s": "Prior-Day GloFAS Discharge (m³/s)",
    "discharge_3d_avg_m3s": "Prior 3-Day Avg Discharge (m³/s)",
    "discharge_7d_avg_m3s": "Prior 7-Day Avg Discharge (m³/s)",
    "discharge_change_3d_m3s": "Prior 3-Day Discharge Trend (m³/s)",
    "sin_doy": "Seasonality (sin day-of-year)",
    "cos_doy": "Seasonality (cos day-of-year)",
    "prev_water_pct": "Last Clean Sentinel-1 Water (%)",
    "days_since_prev_pass": "Days Since Previous State",
}


def _doy_trig(date_str: str) -> tuple[float, float]:
    dt = pd.to_datetime(date_str)
    doy = int(dt.day_of_year)
    angle = 2.0 * math.pi * doy / 365.25
    return round(math.sin(angle), 5), round(math.cos(angle), 5)


def _tier_from_water_pct(water_pct: float) -> tuple[str, str]:
    if water_pct >= 60.0:
        return "HIGH", "PRIORITIZE_FIELD_ASSESSMENT"
    if water_pct >= 25.0:
        return "MODERATE", "INCREASE_MONITORING"
    return "LOW", "NORMAL_MONITORING"


def build_training_dataset(
    hist_csv: str = HIST_CSV_DEFAULT,
    hydromet_csv: str = HYDROMET_CSV_DEFAULT,
) -> pd.DataFrame:
    """Align clean Sentinel-1 observations with strictly lagged (t-1 day) hydromet drivers."""
    if not os.path.exists(hist_csv):
        raise FileNotFoundError(f"Missing Sentinel-1 historical CSV: {hist_csv}")
    if not os.path.exists(hydromet_csv):
        raise FileNotFoundError(
            f"Missing hydromet archive CSV: {hydromet_csv}. "
            "Run `python multi_source_fetcher.py --build-archive --start-date 2024-01-01` first."
        )

    s1 = risk_engine.load_historical_data(hist_csv).copy()
    s1["obs_date"] = s1["obs_date"].astype(str)
    s1 = s1.sort_values("obs_date").reset_index(drop=True)

    # Filter out unusable rows and variable-pass monsoon under-detection artifacts
    clean_rows = []
    for _, row in s1.iterrows():
        eval_res = risk_engine.evaluate_observation(row, None)
        if eval_res.get("risk_level") == "UNKNOWN":
            continue
        clean_rows.append(
            {
                "obs_date": str(row["obs_date"]),
                "water_pct": float(eval_res["water_pct_of_shalla"]),
                "water_area_km2": float(eval_res["water_area_km2"]),
                "risk_level": str(eval_res["risk_level"]),
            }
        )
    s1_clean = pd.DataFrame(clean_rows).sort_values("obs_date").reset_index(drop=True)
    if len(s1_clean) < 30:
        raise ValueError(f"Too few clean Sentinel-1 rows for ML training: {len(s1_clean)}")

    # Strictly lagged satellite state (zero future leakage)
    s1_clean["dt"] = pd.to_datetime(s1_clean["obs_date"])
    s1_clean["prev_water_pct"] = s1_clean["water_pct"].shift(1)
    s1_clean["days_since_prev_pass"] = (s1_clean["dt"] - s1_clean["dt"].shift(1)).dt.days

    # Strictly lag hydromet features by 1 day so same-day weather is never leaked
    hydro = pd.read_csv(hydromet_csv)
    hydro["obs_date"] = hydro["obs_date"].astype(str)
    hydro = hydro.sort_values("obs_date").reset_index(drop=True)
    for col in HYDROMET_FEATURE_COLS:
        if col in hydro.columns:
            hydro[col] = hydro[col].shift(1)

    merged = pd.merge(s1_clean, hydro, on="obs_date", how="inner")
    trig = merged["obs_date"].apply(_doy_trig)
    merged["sin_doy"] = [t[0] for t in trig]
    merged["cos_doy"] = [t[1] for t in trig]
    merged["year"] = merged["dt"].dt.year
    merged["is_high_flood"] = (merged["water_pct"] >= 60.0).astype(int)
    merged["is_mod_or_high"] = (merged["water_pct"] >= 25.0).astype(int)

    merged = merged.dropna(subset=FEATURE_COLS + ["water_pct"]).reset_index(drop=True)
    return merged


def train_and_evaluate(
    hist_csv: str = HIST_CSV_DEFAULT,
    hydromet_csv: str = HYDROMET_CSV_DEFAULT,
    model_path: str = MODEL_PATH_DEFAULT,
    metrics_path: str = METRICS_PATH_DEFAULT,
    split_year: int = 2026,
) -> dict[str, Any]:
    """Train Random Forest regressor + classifiers with strict 2024–2025 vs 2026 split."""
    df = build_training_dataset(hist_csv=hist_csv, hydromet_csv=hydromet_csv)

    train_df = df[df["year"] < split_year].copy()
    test_df = df[df["year"] >= split_year].copy()

    if len(train_df) < 20 or len(test_df) < 10:
        cut = int(len(df) * 0.8)
        train_df = df.iloc[:cut].copy()
        test_df = df.iloc[cut:].copy()
        split_desc = f"Chronological 80/20 split ({len(train_df)} train / {len(test_df)} test)"
    else:
        split_desc = f"Temporal split: train < {split_year} ({len(train_df)} rows) vs test >= {split_year} ({len(test_df)} rows)"

    X_train = train_df[FEATURE_COLS].values
    y_train_reg = train_df["water_pct"].values
    y_train_high = train_df["is_high_flood"].values

    X_test = test_df[FEATURE_COLS].values
    y_test_reg = test_df["water_pct"].values
    y_test_high = test_df["is_high_flood"].values

    # 1. Evaluation models (strictly trained on train_df only)
    rf_reg_eval = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    rf_reg_eval.fit(X_train, y_train_reg)
    y_pred_test = np.clip(rf_reg_eval.predict(X_test), 0.0, 100.0)

    # Naive persistence benchmark: repeat previous clean Sentinel-1 water %
    y_persist_test = test_df["prev_water_pct"].values

    mae_ml = float(mean_absolute_error(y_test_reg, y_pred_test))
    mae_persist = float(mean_absolute_error(y_test_reg, y_persist_test))
    r2_ml = float(r2_score(y_test_reg, y_pred_test))
    r2_persist = float(r2_score(y_test_reg, y_persist_test))

    pred_tiers = [_tier_from_water_pct(v)[0] for v in y_pred_test]
    persist_tiers = [_tier_from_water_pct(v)[0] for v in y_persist_test]
    true_tiers = [_tier_from_water_pct(v)[0] for v in y_test_reg]
    tier_acc_ml = float(np.mean([p == t for p, t in zip(pred_tiers, true_tiers)]))
    tier_acc_persist = float(np.mean([p == t for p, t in zip(persist_tiers, true_tiers)]))

    rf_high_eval = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf_high_eval.fit(X_train, y_train_high)
    if len(np.unique(y_test_high)) == 2:
        p_high_test = rf_high_eval.predict_proba(X_test)[:, 1]
        auc_high_ml = round(float(roc_auc_score(y_test_high, p_high_test)), 4)
        # Continuous persistence score for fair ROC-AUC comparison
        auc_high_persist = round(float(roc_auc_score(y_test_high, y_persist_test)), 4)
    else:
        auc_high_ml = None
        auc_high_persist = None

    # 2. Final deployment models trained on all clean historical rows (after honest holdout scoring)
    X_all = df[FEATURE_COLS].values
    y_all_reg = df["water_pct"].values
    y_all_high = df["is_high_flood"].values
    y_all_mod = df["is_mod_or_high"].values

    rf_reg_full = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    rf_reg_full.fit(X_all, y_all_reg)

    rf_high_full = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf_high_full.fit(X_all, y_all_high)

    rf_mod_full = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf_mod_full.fit(X_all, y_all_mod)

    importances = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "importance": round(float(imp), 4),
            }
            for col, imp in zip(FEATURE_COLS, rf_reg_full.feature_importances_)
        ],
        key=lambda d: -d["importance"],
    )
    feature_medians = {col: round(float(df[col].median()), 4) for col in FEATURE_COLS}

    metrics = {
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": "floodlens-rf-v2.1",
        "split_description": split_desc,
        "total_clean_samples": int(len(df)),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "date_range": [str(df["obs_date"].min()), str(df["obs_date"].max())],
        "holdout_metrics": {
            "ml_mae_pct_points": round(mae_ml, 2),
            "persistence_mae_pct_points": round(mae_persist, 2),
            "ml_r2": round(r2_ml, 4),
            "persistence_r2": round(r2_persist, 4),
            "tier_accuracy_pct": round(tier_acc_ml * 100.0, 2),
            "persistence_tier_accuracy_pct": round(tier_acc_persist * 100.0, 2),
            "high_flood_roc_auc": auc_high_ml,
            "persistence_high_flood_roc_auc": auc_high_persist,
            "beats_persistence_mae": bool(mae_ml < mae_persist),
        },
        "feature_importances": importances,
        "scientific_note": (
            "Experimental water-extent estimate trained on 2024–2026 Sentinel-1 + strictly lagged (t-1 day) "
            "Open-Meteo ERA5 rainfall and GloFAS 5 km river discharge proxy. Single model rolled forward "
            "recursively (+24h/+48h/+72h) — not separately horizon-trained or validated. Benchmarked "
            "honestly against naive satellite persistence; never used to trigger physical hardware alerts."
        ),
    }

    os.makedirs(os.path.dirname(model_path) or MODEL_DIR, exist_ok=True)
    bundle = {
        "reg_model": rf_reg_full,
        "high_clf": rf_high_full,
        "mod_clf": rf_mod_full,
        "feature_cols": FEATURE_COLS,
        "feature_medians": feature_medians,
        "metrics": metrics,
    }
    joblib.dump(bundle, model_path)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def _predict_single_horizon(
    bundle: dict[str, Any],
    feature_dict: dict[str, float],
    data_health_conf: float,
    horizon_idx: int,
    days_since_real_satellite: float,
) -> dict[str, Any]:
    """Run all 200 trees for a single horizon and compute mean, p10–p90 spread, and availability score."""
    cols = bundle["feature_cols"]
    medians = bundle["feature_medians"]
    imputed_cols: list[str] = []

    row_vals = []
    for c in cols:
        val = feature_dict.get(c)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            row_vals.append(float(medians[c]))
            imputed_cols.append(c)
        else:
            row_vals.append(float(val))
    X = np.array([row_vals], dtype=float)

    reg = bundle["reg_model"]
    high_clf = bundle["high_clf"]
    mod_clf = bundle["mod_clf"]

    # Tree-level spread across all 200 estimators
    tree_preds = np.clip(np.array([est.predict(X)[0] for est in reg.estimators_]), 0.0, 100.0)
    mean_water = float(np.mean(tree_preds))
    std_water = float(np.std(tree_preds))
    p10_water = float(np.percentile(tree_preds, 10))
    p90_water = float(np.percentile(tree_preds, 90))

    if len(high_clf.classes_) == 2 and 1 in high_clf.classes_:
        idx1 = list(high_clf.classes_).index(1)
        high_tree_probs = np.array([est.predict_proba(X)[0][idx1] for est in high_clf.estimators_])
        prob_high = float(np.mean(high_tree_probs)) * 100.0
        prob_high_std = float(np.std(high_tree_probs)) * 100.0
    else:
        prob_high = 100.0 if mean_water >= 60.0 else 0.0
        prob_high_std = 0.0

    if len(mod_clf.classes_) == 2 and 1 in mod_clf.classes_:
        idx1_m = list(mod_clf.classes_).index(1)
        prob_mod_plus = float(mod_clf.predict_proba(X)[0][idx1_m]) * 100.0
    else:
        prob_mod_plus = 100.0 if mean_water >= 25.0 else 0.0

    ensemble_agreement = max(0.35, 1.0 - min(std_water / 25.0, 0.50))
    staleness_factor = max(0.65, 1.0 - max(0.0, days_since_real_satellite - 3.0) * 0.025)
    horizon_factor = max(0.80, 1.0 - horizon_idx * 0.04)
    impute_penalty = max(0.60, 1.0 - 0.08 * len(imputed_cols))

    confidence_score = round(
        float(
            np.clip(
                ensemble_agreement * data_health_conf * staleness_factor * horizon_factor * impute_penalty,
                0.10,
                0.99,
            )
        ),
        3,
    )
    conf_tier = "HIGH" if confidence_score >= 0.78 else ("MEDIUM" if confidence_score >= 0.55 else "LOW")

    tier, action = _tier_from_water_pct(mean_water)
    return {
        "predicted_water_pct": round(mean_water, 2),
        "uncertainty_std_pct": round(std_water, 2),
        "interval_p10_pct": round(p10_water, 2),
        "interval_p90_pct": round(p90_water, 2),
        "prob_high_flood_pct": round(prob_high, 1),
        "prob_high_uncertainty_pct": round(prob_high_std, 1),
        "prob_mod_or_high_pct": round(prob_mod_plus, 1),
        "estimated_risk_tier": tier,
        "recommended_action": action,
        "confidence_score": confidence_score,
        "confidence_tier": conf_tier,
        "imputed_features": imputed_cols,
    }


def predict_horizons(
    hist_csv: str = HIST_CSV_DEFAULT,
    snapshot_json: str = SNAPSHOT_JSON_DEFAULT,
    model_path: str = MODEL_PATH_DEFAULT,
    out_json: str = OUTLOOK_JSON_DEFAULT,
    override_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate +24h, +48h, +72h experimental rollout with consistent step-gap tracking."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python ml_outlook.py --train` first."
        )
    bundle = joblib.load(model_path)

    s1 = risk_engine.load_historical_data(hist_csv).sort_values("obs_date").reset_index(drop=True)
    last_clean = None
    for idx in range(len(s1) - 1, -1, -1):
        ev = risk_engine.evaluate_observation(s1.iloc[idx], None)
        if ev.get("risk_level") != "UNKNOWN":
            last_clean = {
                "obs_date": str(s1.iloc[idx]["obs_date"]),
                "water_pct": float(ev["water_pct_of_shalla"]),
                "water_area_km2": float(ev["water_area_km2"]),
                "risk_level": str(ev["risk_level"]),
            }
            break
    if last_clean is None:
        raise ValueError("No clean Sentinel-1 row found in historical CSV.")

    if override_snapshot is not None:
        snap = override_snapshot
    else:
        if not os.path.exists(snapshot_json):
            raise FileNotFoundError(
                f"Multi-source snapshot missing ({snapshot_json}). Run `python multi_source_fetcher.py` first."
            )
        with open(snapshot_json, "r", encoding="utf-8") as fh:
            snap = json.load(fh)

    dh = snap.get("data_health", {})
    dh_conf = float(dh.get("confidence_score", 0.65))
    recent = snap.get("recent_summary", {})
    horizons_in = snap.get("horizons", {})
    daily_table = snap.get("daily_table", [])
    daily_by_date = {str(r.get("obs_date")): r for r in daily_table if r.get("obs_date")}

    last_real_dt = pd.to_datetime(last_clean["obs_date"])
    prev_state_dt = last_real_dt
    prev_water = last_clean["water_pct"]
    out_horizons: dict[str, Any] = {}

    for h_idx, label in enumerate(("24h", "48h", "72h")):
        h_in = horizons_in.get(label)
        if not h_in:
            continue
        t_date = str(h_in["target_date"])
        t_dt = pd.to_datetime(t_date)
        d_row = daily_by_date.get(t_date, {})
        sin_doy, cos_doy = _doy_trig(t_date)

        # Matched step gap: matches the timestamp of prev_water (real pass at 24h, prior prediction at 48h/72h)
        days_since_prev_state = max(1, int((t_dt - prev_state_dt).days))
        days_since_real_sat = max(1, int((t_dt - last_real_dt).days))

        feat = {
            "rainfall_mm": d_row.get("rainfall_mm", h_in.get("forecast_rainfall_mm")),
            "rain_3d_mm": d_row.get("rain_3d_mm", h_in.get("cumulative_rain_3d_mm")),
            "rain_7d_mm": d_row.get("rain_7d_mm", h_in.get("cumulative_rain_7d_mm")),
            "rain_14d_mm": d_row.get("rain_14d_mm", recent.get("rain_14d_mm")),
            "river_discharge_m3s": d_row.get("river_discharge_m3s", h_in.get("forecast_discharge_m3s")),
            "discharge_3d_avg_m3s": d_row.get("discharge_3d_avg_m3s", recent.get("discharge_3d_avg_m3s")),
            "discharge_7d_avg_m3s": d_row.get("discharge_7d_avg_m3s", recent.get("discharge_7d_avg_m3s")),
            "discharge_change_3d_m3s": d_row.get("discharge_change_3d_m3s", recent.get("discharge_change_3d_m3s")),
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
            "prev_water_pct": prev_water,
            "days_since_prev_pass": days_since_prev_state,
        }
        pred = _predict_single_horizon(
            bundle,
            feat,
            data_health_conf=dh_conf,
            horizon_idx=h_idx,
            days_since_real_satellite=days_since_real_sat,
        )
        pred["target_date"] = t_date
        pred["drivers"] = {
            "forecast_rainfall_mm": feat["rainfall_mm"],
            "rain_7d_mm": feat["rain_7d_mm"],
            "forecast_discharge_m3s": feat["river_discharge_m3s"],
            "days_since_last_satellite": days_since_real_sat,
            "days_since_prev_state": days_since_prev_state,
        }
        out_horizons[label] = pred

        # Advance BOTH state value and state timestamp together
        prev_water = pred["predicted_water_pct"]
        prev_state_dt = t_dt

    result = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": bundle["metrics"]["model_version"],
        "last_clean_satellite": last_clean,
        "data_health": dh,
        "holdout_metrics": bundle["metrics"]["holdout_metrics"],
        "top_features": bundle["metrics"]["feature_importances"][:5],
        "horizons": out_horizons,
        "caveat": bundle["metrics"]["scientific_note"],
    }

    if out_json:
        os.makedirs(os.path.dirname(out_json) or "cache", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="FLOODLENS v2 Experimental Water-Extent Estimate.")
    parser.add_argument("--train", action="store_true", help="Train and evaluate the Random Forest models.")
    parser.add_argument("--predict", action="store_true", help="Generate +24h/+48h/+72h experimental rollout JSON.")
    parser.add_argument("--hist-csv", default=HIST_CSV_DEFAULT)
    parser.add_argument("--hydromet-csv", default=HYDROMET_CSV_DEFAULT)
    parser.add_argument("--snapshot-json", default=SNAPSHOT_JSON_DEFAULT)
    args = parser.parse_args()

    if not args.train and not args.predict:
        args.train = True
        args.predict = True

    if args.train:
        m = train_and_evaluate(hist_csv=args.hist_csv, hydromet_csv=args.hydromet_csv)
        hm = m["holdout_metrics"]
        print(f"\n=== ML Model Trained ({m['model_version']}) ===")
        print(f"Split: {m['split_description']} | Clean range: {m['date_range'][0]} .. {m['date_range'][1]}")
        print(
            f"Holdout MAE       : RF={hm['ml_mae_pct_points']} pp vs Persistence={hm['persistence_mae_pct_points']} pp"
        )
        print(
            f"Holdout R²        : RF={hm['ml_r2']} vs Persistence={hm['persistence_r2']}"
        )
        print(
            f"Holdout Tier Acc  : RF={hm['tier_accuracy_pct']}% vs Persistence={hm['persistence_tier_accuracy_pct']}%"
        )
        print(
            f"Holdout HIGH AUC  : RF={hm['high_flood_roc_auc']} vs Persistence={hm['persistence_high_flood_roc_auc']}"
        )
        print("Top 5 Feature Importances:")
        for f in m["feature_importances"][:5]:
            print(f"  {f['label']:36s}: {f['importance']:.4f}")

    if args.predict:
        out = predict_horizons(hist_csv=args.hist_csv, snapshot_json=args.snapshot_json)
        ls = out["last_clean_satellite"]
        print(
            f"\n=== Experimental 24h / 48h / 72h Rollout (Anchor: {ls['obs_date']} = {ls['water_pct']:.2f}% {ls['risk_level']}) ==="
        )
        for h, row in out["horizons"].items():
            print(
                f"  +{h} ({row['target_date']}): "
                f"water={row['predicted_water_pct']:.1f}% "
                f"[p10–p90: {row['interval_p10_pct']:.1f}–{row['interval_p90_pct']:.1f}%, ±{row['uncertainty_std_pct']:.1f}] | "
                f"P(HIGH)={row['prob_high_flood_pct']:.1f}% | "
                f"tier={row['estimated_risk_tier']} | "
                f"step_gap={row['drivers']['days_since_prev_state']}d | "
                f"sat_age={row['drivers']['days_since_last_satellite']}d | "
                f"avail={row['confidence_score']} ({row['confidence_tier']})"
            )
        print(f"\nSaved outlook to {OUTLOOK_JSON_DEFAULT}")


if __name__ == "__main__":
    main()