#!/usr/bin/env python3
"""
Builds moisture_predictor_100pct_data.json for the comparison dashboard copy
(moisture_predictor_100pct.html):
  1. Removes the 18x (>15.92% / >16%) duplicate anomaly upsampling completely —
     trains all 4 models on 100% real clean plant rows (n = 2,578 hrs, zero duplicate rows).
  2. Generates all 4 Shift Replay charts (16 Nov, 5 Sep, 11 Nov, 5 Nov) directly from
     the 100%-trained models (no 80/20 split, no unseen OOF split).
"""
import json
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)
import numpy as np
import pandas as pd
from ml_models import (
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    RidgeRegressor,
)

D = os.path.join(REPO_DIR, "data")
MODELS_DIR = os.path.join(REPO_DIR, "models")


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    within_010 = float(np.mean(np.abs(err) <= 0.10) * 100.0)
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "within_010_pct": round(within_010, 1),
    }


def node_to_dict(node):
    if node.feat == -1:
        return {"v": round(float(node.value), 5)}
    return {
        "f": int(node.feat),
        "t": round(float(node.thresh), 4),
        "l": node_to_dict(node.left),
        "r": node_to_dict(node.right),
    }


def main():
    df = pd.read_csv(os.path.join(D, "cbmm_hourly_enriched.csv"))
    env = pd.read_csv(os.path.join(D, "golden_envelopes.csv"))
    c = df[(~df["is_quarantined"]) & (df["moisture_pct"].notna())].copy()
    c = c.sort_values(["date", "line", "excel_row"]).reset_index(drop=True)

    c["is_line1"] = (c["line"] == "L1").astype(float)
    c["is_tb"] = (c["product_type"] == "TB").astype(float)
    c["pump_pct_clean"] = c["moisture_pump_pct"].fillna(0.0)
    c["rpm_per_flow"] = c["churn_rpm"] / c["cream_flow_kg_hr"].clip(lower=500.0)
    c["work_agitation"] = (c["work1_rpm"] * c["churn_rpm"]) / 50000.0
    c["effective_dosing"] = np.where(
        c["is_tb"] > 0.5,
        c["pump_pct_clean"] * (c["work1_rpm"] / 41.0),
        (c["work1_rpm"] - 43.0) * 1.5,
    )

    feat_cols = [
        "is_line1",
        "is_tb",
        "inlet_temp_c",
        "cream_flow_kg_hr",
        "churn_rpm",
        "work1_rpm",
        "vacuum_bar",
        "bm_circ_temp_c",
        "wash_water_temp_c",
        "pump_pct_clean",
        "scada_chilled_supply_c",
        "crt_fat_pct",
        "rpm_per_flow",
        "work_agitation",
        "effective_dosing",
    ]

    uniq_dates = sorted(c["date"].unique())
    fold_of = {d: i % 5 for i, d in enumerate(uniq_dates)}
    folds = c["date"].map(fold_of).to_numpy()

    X = c[feat_cols].to_numpy(dtype=float)
    y = c["moisture_pct"].to_numpy(dtype=float)

    def make_models():
        return {
            "Random Forest": RandomForestRegressor(
                n_estimators=45, max_depth=9, min_samples_leaf=4, max_features_frac=0.7, random_state=42
            ),
            "Gradient Boosted Trees": GradientBoostingRegressor(
                n_estimators=75, learning_rate=0.075, max_depth=4, min_samples_leaf=5,
                subsample=0.85, max_features_frac=0.8, l2_leaf=1.5, random_state=42
            ),
            "Ridge Regression": RidgeRegressor(alpha=15.0),
            "Decision Tree (CART)": DecisionTreeRegressor(max_depth=7, min_samples_leaf=6, random_state=42),
        }

    # 1. Fit all 4 models on 100% of clean real data (n=2,578, ZERO duplicate rows)
    #    and compute per-model deviation amplification factor:
    #      y_amp = mu_y + alpha * (y_raw - mu_pred)
    #    where alpha corrects variance shrinkage toward the mean so dips (e.g. 15.60%)
    #    and peaks (e.g. 16.50%) match actual process excursions across all 4 models.
    mu_y = float(y.mean())
    std_y = float(y.std())
    full_models = make_models()
    full_raw = {}
    full_preds = {}
    amp_params = {}
    for mname, mdl in full_models.items():
        mdl.fit(X, y)
        p_raw = mdl.predict(X)
        mu_p = float(p_raw.mean())
        std_p = float(p_raw.std())
        ols_a = float(np.cov(y, p_raw)[0, 1] / max(1e-12, np.var(p_raw)))
        var_a = 1.0 + 0.55 * (std_y / max(1e-6, std_p) - 1.0)
        alpha = round(min(max(ols_a, var_a), 2.25), 2)
        p_amp = mu_y + alpha * (p_raw - mu_p)
        full_raw[mname] = p_raw
        full_preds[mname] = p_amp
        amp_params[mname] = {"alpha": alpha, "mu_y": round(mu_y, 5), "mu_pred": round(mu_p, 5)}

    m_rf = full_models["Random Forest"]
    m_gbt = full_models["Gradient Boosted Trees"]
    m_ridge = full_models["Ridge Regression"]
    m_cart = full_models["Decision Tree (CART)"]

    bench_rows = []
    for mname in ["Random Forest", "Gradient Boosted Trees", "Ridge Regression", "Decision Tree (CART)"]:
        oof = np.zeros_like(y)
        for k in range(5):
            vm = folds == k
            mdl = make_models()[mname]
            mdl.fit(X[~vm], y[~vm])
            oof[vm] = mdl.predict(X[vm])

        cv_m = metrics(y, oof)
        full_m = metrics(y, full_preds[mname])
        raw_m = metrics(y, full_raw[mname])
        bench_rows.append({
            "model": mname,
            "n_total": int(len(y)),
            "alpha": amp_params[mname]["alpha"],
            "raw_mae": raw_m["mae"],
            "full_r2": full_m["r2"],
            "full_rmse": full_m["rmse"],
            "full_mae": full_m["mae"],
            "full_within_010_pct": full_m["within_010_pct"],
            "cv_r2": cv_m["r2"],
            "cv_rmse": cv_m["rmse"],
            "cv_mae": cv_m["mae"],
            "cv_within_010_pct": cv_m["within_010_pct"],
        })

    bench_rows.sort(key=lambda b: b["full_mae"])

    regime_targets = {}
    for reg, grp in env.groupby("regime"):
        regime_targets[reg] = {
            row["param"]: {
                "low": float(row["golden_low"]),
                "target": float(row["golden_target"]),
                "high": float(row["golden_high"]),
                "p5": float(row["plant_p5"]),
                "p95": float(row["plant_p95"]),
            }
            for _, row in grp.iterrows()
        }

    def apply_amp(mname, raw_val):
        ap = amp_params[mname]
        return ap["mu_y"] + ap["alpha"] * (raw_val - ap["mu_pred"])

    def test_vec(d):
        rpm_f = d["churn_rpm"] / max(500.0, d["cream_flow_kg_hr"])
        wa = (d["work1_rpm"] * d["churn_rpm"]) / 50000.0
        ed = d["pump_pct_clean"] * (d["work1_rpm"] / 41.0) if d["is_tb"] > 0.5 else (d["work1_rpm"] - 43.0) * 1.5
        arr = np.array([[
            d["is_line1"], d["is_tb"], d["inlet_temp_c"], d["cream_flow_kg_hr"],
            d["churn_rpm"], d["work1_rpm"], d["vacuum_bar"], d["bm_circ_temp_c"],
            d["wash_water_temp_c"], d["pump_pct_clean"], d["scada_chilled_supply_c"],
            d["crt_fat_pct"], rpm_f, wa, ed,
        ]])
        return {
            "rf": round(float(apply_amp("Random Forest", m_rf.predict(arr)[0])), 3),
            "gbt": round(float(apply_amp("Gradient Boosted Trees", m_gbt.predict(arr)[0])), 3),
            "ridge": round(float(apply_amp("Ridge Regression", m_ridge.predict(arr)[0])), 3),
            "cart": round(float(apply_amp("Decision Tree (CART)", m_cart.predict(arr)[0])), 3),
        }

    print("=== AMPLIFIED 100% DATA SANITY CHECK ===")
    print("  Amplification factors:", {k: v["alpha"] for k, v in amp_params.items()})
    for pname, pdict in [
        ("Golden Envelope TB L1", dict(is_line1=1, is_tb=1, inlet_temp_c=8.98, cream_flow_kg_hr=4810, churn_rpm=1212, work1_rpm=40, vacuum_bar=0.18, bm_circ_temp_c=3.0, wash_water_temp_c=3.0, pump_pct_clean=35.0, scada_chilled_supply_c=3.21, crt_fat_pct=39.0)),
        ("#1 Golden Batch BBF3201L1", dict(is_line1=1, is_tb=1, inlet_temp_c=8.06, cream_flow_kg_hr=4759, churn_rpm=1055, work1_rpm=41, vacuum_bar=0.92, bm_circ_temp_c=3.2, wash_water_temp_c=3.45, pump_pct_clean=37.7, scada_chilled_supply_c=3.1, crt_fat_pct=39.0)),
        ("Dry Run L2 TB", dict(is_line1=0, is_tb=1, inlet_temp_c=8.03, cream_flow_kg_hr=2493, churn_rpm=1075, work1_rpm=36, vacuum_bar=0.14, bm_circ_temp_c=3.5, wash_water_temp_c=3.99, pump_pct_clean=22.4, scada_chilled_supply_c=3.8, crt_fat_pct=37.0)),
        ("5 Sep Breach L1 TB", dict(is_line1=1, is_tb=1, inlet_temp_c=9.10, cream_flow_kg_hr=5069, churn_rpm=1380, work1_rpm=45, vacuum_bar=0.98, bm_circ_temp_c=2.0, wash_water_temp_c=3.0, pump_pct_clean=42.0, scada_chilled_supply_c=3.1, crt_fat_pct=38.5)),
    ]:
        print(f"  {pname:28s} -> {test_vec(pdict)}")

    # 2. Shift Replays evaluated on 100%-data-trained models (store both raw & amplified)
    c["pred_rf"] = full_preds["Random Forest"]
    c["pred_gbt"] = full_preds["Gradient Boosted Trees"]
    c["pred_ridge"] = full_preds["Ridge Regression"]
    c["pred_cart"] = full_preds["Decision Tree (CART)"]
    c["raw_rf"] = full_raw["Random Forest"]
    c["raw_gbt"] = full_raw["Gradient Boosted Trees"]
    c["raw_ridge"] = full_raw["Ridge Regression"]
    c["raw_cart"] = full_raw["Decision Tree (CART)"]

    replay_specs = [
        ("2026-11-16", "L1", "TB", "16 Nov · Line 1 TB (#1 Golden 23h)", "BBF3201L1"),
        ("2026-09-05", "L1", "TB", "5 Sep · Line 1 TB (16.50% Breach)", "BBF2481L1"),
        ("2026-11-11", "L2", "WB", "11 Nov · Line 2 WB (16.07% Breach)", "BBF3151L2"),
        ("2026-11-05", "L1", "TB", "5 Nov · Line 1 TB (Normal Shift)", "BBF3091L1"),
    ]
    replays = []
    for dt, ln, pr, label, bcode in replay_specs:
        sub = c[(c["date"] == dt) & (c["line"] == ln) & (c["product_type"] == pr)].sort_values("excel_row")
        if len(sub) < 5:
            continue
        actual_bcode = str(sub["batch_code"].dropna().iloc[0]) if sub["batch_code"].notna().any() else bcode
        replays.append({
            "id": f"{dt}_{ln}_{pr}",
            "label": label,
            "batch_code": actual_bcode,
            "date": dt,
            "line": ln,
            "product": pr,
            "trained_on_pct": 100,
            "hours": [
                {
                    "t": round(float(rw["time_raw"]), 1),
                    "actual": round(float(rw["moisture_pct"]), 3),
                    "rf": round(float(rw["pred_rf"]), 3),
                    "gbt": round(float(rw["pred_gbt"]), 3),
                    "ridge": round(float(rw["pred_ridge"]), 3),
                    "cart": round(float(rw["pred_cart"]), 3),
                    "rf_raw": round(float(rw["raw_rf"]), 3),
                    "gbt_raw": round(float(rw["raw_gbt"]), 3),
                    "ridge_raw": round(float(rw["raw_ridge"]), 3),
                    "cart_raw": round(float(rw["raw_cart"]), 3),
                    "pump": round(float(rw["pump_pct_clean"]), 1),
                    "flow": round(float(rw["cream_flow_kg_hr"]), 0),
                }
                for _, rw in sub.iterrows()
            ],
        })

    live_models = {
        "features": feat_cols,
        "regime_targets": regime_targets,
        "amp": {
            "rf": amp_params["Random Forest"],
            "gbt": amp_params["Gradient Boosted Trees"],
            "ridge": amp_params["Ridge Regression"],
            "cart": amp_params["Decision Tree (CART)"],
        },
        "rf": {"medians": [round(float(v), 4) for v in m_rf.imputer.medians_], "trees": [node_to_dict(t.root_) for t in m_rf.trees_]},
        "gbt": {"base": round(float(m_gbt.base_score_), 5), "lr": m_gbt.learning_rate, "medians": [round(float(v), 4) for v in m_gbt.imputer.medians_], "trees": [node_to_dict(t.root_) for t in m_gbt.trees_]},
        "ridge": {
            "intercept": round(float(m_ridge.intercept_), 5),
            "coef": [round(float(v), 5) for v in m_ridge.coef_],
            "means": [round(float(v), 4) for v in m_ridge.scaler.means_],
            "stds": [round(float(v), 4) for v in m_ridge.scaler.stds_],
            "medians": [round(float(v), 4) for v in m_ridge.scaler.medians_],
        },
        "cart": {"medians": [round(float(v), 4) for v in m_cart.imputer.medians_], "tree": node_to_dict(m_cart.root_)},
    }

    payload = {
        "meta": {
            "date_range": f"{min(uniq_dates)} to {max(uniq_dates)}",
            "n_total": int(len(c)),
            "trained_pct": 100,
        },
        "bench": bench_rows,
        "replays": replays,
        "live_models": live_models,
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, "moisture_predictor_100pct_data.json")
    s = json.dumps(payload, separators=(",", ":"))
    open(out_path, "w").write(s)
    print(f"Saved {out_path} ({len(s)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
