#!/usr/bin/env python3
"""
Step 3: Banas-III Golden Batch Scoring, Date-Grouped Cross-Validated ML Benchmark,
Feature Importance, Interpretable Rules, and Golden Operating Envelope Extraction.

Outputs:
  - /home/aum/Walm/data_processed/batch_scores.csv
  - /home/aum/Walm/data_processed/ml_benchmark.csv
  - /home/aum/Walm/data_processed/golden_envelopes.csv
  - /home/aum/Walm/data_processed/golden_batch_results.json  (complete payload for UI)
"""
import json
import os
import time
import numpy as np
import pandas as pd

from ml_models import (
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    RidgeRegressor,
)

OUT_DIR = "/home/aum/Walm/data_processed"


def clamp(v, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, v)))


def r2_rmse_mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - (ss_res / max(1e-12, ss_tot))
    return r2, rmse, mae


def date_grouped_cv_benchmark(df_sub, feature_cols, target_col, n_splits=5):
    """
    Evaluate all 4 ML models using 5-fold date-grouped cross-validation
    (all observations from the same calendar date stay in the same fold -> zero same-day leakage!)
    plus an 80/20 chronological out-of-time holdout check.
    """
    sub = df_sub.dropna(subset=[target_col]).copy()
    sub = sub.sort_values("date").reset_index(drop=True)
    X = sub[feature_cols].to_numpy(dtype=float)
    y = sub[target_col].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()
    uniq_dates = np.array(sorted(sub["date"].unique()))

    # Interleaved chronological date folds across the 4 months so every fold spans Aug..Nov
    fold_of_date = {d: (i % n_splits) for i, d in enumerate(uniq_dates)}
    folds = np.array([fold_of_date[d] for d in dates])

    # Chronological 80/20 split cutoff
    split_idx = int(0.80 * len(uniq_dates))
    oot_train_dates = set(uniq_dates[:split_idx])
    oot_train_mask = np.array([d in oot_train_dates for d in dates])

    def make_models():
        return {
            "Ridge Regression": RidgeRegressor(alpha=25.0),
            "Decision Tree (CART)": DecisionTreeRegressor(max_depth=4, min_samples_leaf=max(6, len(sub) // 45), random_state=42),
            "Random Forest": RandomForestRegressor(
                n_estimators=90,
                max_depth=7,
                min_samples_leaf=max(4, len(sub) // 80),
                max_features_frac=0.6,
                random_state=42,
            ),
            "Gradient Boosted Trees": GradientBoostingRegressor(
                n_estimators=110,
                learning_rate=0.045,
                max_depth=3,
                min_samples_leaf=max(5, len(sub) // 65),
                subsample=0.8,
                max_features_frac=0.7,
                l2_leaf=6.0,
                random_state=42,
            ),
        }

    results = []
    oof_preds_by_model = {}
    perm_importances = {}

    for mname in make_models().keys():
        t0 = time.time()
        oof = np.zeros_like(y)
        fold_fis = []
        for k in range(n_splits):
            val_m = folds == k
            tr_m = ~val_m
            model = make_models()[mname]
            model.fit(X[tr_m], y[tr_m])
            oof[val_m] = model.predict(X[val_m])
            if hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
                fold_fis.append(model.feature_importances_)

        cv_r2, cv_rmse, cv_mae = r2_rmse_mae(y, oof)

        # Out-of-time 80/20 evaluation
        m_oot = make_models()[mname]
        m_oot.fit(X[oot_train_mask], y[oot_train_mask])
        oot_pred = m_oot.predict(X[~oot_train_mask])
        oot_r2, oot_rmse, oot_mae = r2_rmse_mae(y[~oot_train_mask], oot_pred)
        elapsed_ms = (time.time() - t0) * 1000.0

        # Fit full model for permutation importance & downstream deployment
        full_model = make_models()[mname]
        full_model.fit(X, y)

        # Out-of-fold permutation importance on final fold / full OOF sensitivity
        rng = np.random.default_rng(42)
        base_rmse = np.sqrt(np.mean((y - full_model.predict(X)) ** 2))
        p_imp = np.zeros(len(feature_cols), dtype=float)
        for j in range(len(feature_cols)):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            shuf_rmse = np.sqrt(np.mean((y - full_model.predict(Xp)) ** 2))
            p_imp[j] = max(0.0, shuf_rmse - base_rmse)
        if p_imp.sum() > 0:
            p_imp /= p_imp.sum()

        tree_fi = np.mean(fold_fis, axis=0) if fold_fis else p_imp
        blended_fi = 0.5 * p_imp + 0.5 * tree_fi
        if blended_fi.sum() > 0:
            blended_fi /= blended_fi.sum()

        perm_importances[mname] = {f: round(float(v), 4) for f, v in zip(feature_cols, blended_fi)}
        oof_preds_by_model[mname] = oof

        results.append({
            "target": target_col,
            "model": mname,
            "n_samples": int(len(y)),
            "cv_r2": round(cv_r2, 4),
            "cv_rmse": round(cv_rmse, 4),
            "cv_mae": round(cv_mae, 4),
            "oot_r2": round(oot_r2, 4),
            "oot_rmse": round(oot_rmse, 4),
            "oot_mae": round(oot_mae, 4),
            "fit_ms": round(elapsed_ms, 1),
        })

    # Sort models by CV RMSE ascending (best first)
    results.sort(key=lambda r: r["cv_rmse"])
    best_model_name = results[0]["model"]
    full_best = make_models()[best_model_name].fit(X, y)
    full_cart = make_models()["Decision Tree (CART)"].fit(X, y)

    return results, best_model_name, perm_importances[best_model_name], full_best, full_cart


def serialize_gbt_or_rf_simulator(df_clean, sim_features):
    """
    Fit dedicated lightweight Gradient Boosted models for TB and WB predicting:
      - moisture_pct
      - butter_temp_c
    so the browser 'What-If Simulator' runs exact tree ensemble inference in JS!
    """
    sim_models = {}

    def node_to_dict(node):
        if node.feat == -1:
            return {"v": round(float(node.value), 5)}
        return {
            "f": int(node.feat),
            "t": round(float(node.thresh), 4),
            "l": node_to_dict(node.left),
            "r": node_to_dict(node.right),
        }

    for prod in ["TB", "WB"]:
        sub = df_clean[df_clean["product_type"] == prod].copy()
        prod_payload = {"features": sim_features, "medians": {}, "ranges": {}, "targets": {}}
        for f in sim_features:
            s = sub[f].dropna()
            prod_payload["medians"][f] = round(float(s.median()), 3) if len(s) else 0.0
            prod_payload["ranges"][f] = [
                round(float(s.quantile(0.05)), 3) if len(s) else 0.0,
                round(float(s.quantile(0.95)), 3) if len(s) else 1.0,
            ]

        for tgt in ["moisture_pct", "butter_temp_c"]:
            st = sub.dropna(subset=[tgt])
            X = st[sim_features].to_numpy(dtype=float)
            y = st[tgt].to_numpy(dtype=float)
            gbt = GradientBoostingRegressor(
                n_estimators=55,
                learning_rate=0.06,
                max_depth=3,
                min_samples_leaf=14,
                subsample=0.85,
                max_features_frac=0.8,
                l2_leaf=5.0,
                random_state=42,
            )
            gbt.fit(X, y)
            prod_payload["targets"][tgt] = {
                "base": round(float(gbt.base_score_), 5),
                "lr": gbt.learning_rate,
                "imputer_medians": [round(float(m), 4) for m in gbt.imputer.medians_],
                "trees": [node_to_dict(t.root_) for t in gbt.trees_],
            }
        sim_models[prod] = prod_payload
    return sim_models


def score_batches(clean):
    """
    Aggregate hourly rows into Line-Day-Product batches (>= 5 logged hours)
    and compute transparent Composite Golden Batch scores (0-100).
    """
    # Compute p90 flow per (product_type, line) so throughput is benchmarked fairly per machine capacity
    p90_flow = (
        clean.groupby(["product_type", "line"])["cream_flow_kg_hr"]
        .quantile(0.90)
        .to_dict()
    )

    batches = []
    hourly_traces = {}

    for (dt, ln, prod), g in clean.groupby(["date", "line", "product_type"]):
        g_moist = g.dropna(subset=["moisture_pct"])
        if len(g_moist) < 5:
            continue

        g = g.sort_values("excel_row")
        batch_id = f"{dt}_{ln}_{prod}"
        bcode = g["batch_code"].dropna().iloc[0] if g["batch_code"].notna().any() else f"{dt.replace('-','')}-{ln}"

        m_mean = float(g_moist["moisture_pct"].mean())
        m_std = float(g_moist["moisture_pct"].std(ddof=0))
        m_min = float(g_moist["moisture_pct"].min())
        m_max = float(g_moist["moisture_pct"].max())
        over16_hrs = int((g_moist["moisture_pct"] > 16.0).sum())
        in_gold_band_pct = float(((g_moist["moisture_pct"] >= 15.85) & (g_moist["moisture_pct"] <= 15.95)).mean() * 100.0)

        # 1. Moisture Score (target 15.90%, max legal 16.00%, tight std)
        # Asymmetric: running >16.00% is penalized severely
        dist_from_1590 = abs(m_mean - 15.90)
        moist_score = 100.0 - 260.0 * dist_from_1590 - 180.0 * m_std - 38.0 * over16_hrs
        if m_max > 15.98 and over16_hrs == 0:
            moist_score -= 8.0 * (m_max - 15.98) / 0.02
        moist_score = clamp(moist_score)

        # 2. Salt & Color Score (TB only)
        if prod == "TB":
            s_ser = g["salt_pct"].dropna()
            c_ser = g["butter_color"].dropna()
            s_mean = float(s_ser.mean()) if len(s_ser) else 2.58
            s_std = float(s_ser.std(ddof=0)) if len(s_ser) > 1 else 0.03
            c_mean = float(c_ser.mean()) if len(c_ser) else 41.0
            c_std = float(c_ser.std(ddof=0)) if len(c_ser) > 1 else 1.0
            salt_sub = clamp(100.0 - 500.0 * abs(s_mean - 2.58) - 350.0 * s_std)
            color_sub = clamp(100.0 - 12.0 * abs(c_mean - 41.0) - 10.0 * c_std)
            salt_color_score = 0.60 * salt_sub + 0.40 * color_sub
        else:
            s_mean, s_std, c_mean, c_std = None, None, None, None
            salt_color_score = None

        # 3. Thermal & Packing Stability Score (ideal exit temp 12.4 - 13.3 C)
        bt_ser = g["butter_temp_c"].dropna()
        bt_mean = float(bt_ser.mean()) if len(bt_ser) else 13.2
        bt_std = float(bt_ser.std(ddof=0)) if len(bt_ser) > 1 else 0.5
        warm_pen = max(0.0, bt_mean - 13.30) * 32.0
        cold_pen = max(0.0, 12.20 - bt_mean) * 20.0
        thermal_score = clamp(100.0 - warm_pen - cold_pen - 16.0 * bt_std)

        # 4. Physical Yield / Low Buttermilk Fat Loss Score
        bm_fat = float(g["bm_fat_pct"].dropna().iloc[0]) if g["bm_fat_pct"].notna().any() else None
        if bm_fat is not None:
            # 0.62% -> 100 pts, 0.75% -> 74 pts, 0.95% -> 34 pts
            yield_bm_score = clamp(100.0 - max(0.0, bm_fat - 0.62) * 200.0)
        else:
            yield_bm_score = 72.0

        # 5. Throughput Efficiency Score (normalized to line-product p90 capacity)
        flow_mean = float(g["cream_flow_kg_hr"].mean())
        cap = p90_flow.get((prod, ln), 4900.0)
        throughput_score = clamp(100.0 * min(1.0, flow_mean / max(1000.0, cap)))

        if prod == "TB":
            golden_score = (
                0.40 * moist_score
                + 0.20 * salt_color_score
                + 0.15 * thermal_score
                + 0.15 * yield_bm_score
                + 0.10 * throughput_score
            )
        else:
            golden_score = (
                0.50 * moist_score
                + 0.20 * thermal_score
                + 0.20 * yield_bm_score
                + 0.10 * throughput_score
            )

        batches.append({
            "batch_id": batch_id,
            "date": dt,
            "month": dt[:7],
            "line": ln,
            "product_type": prod,
            "batch_code": bcode,
            "hours_run": int(len(g)),
            "golden_score": round(golden_score, 2),
            "moisture_score": round(moist_score, 1),
            "salt_color_score": round(salt_color_score, 1) if salt_color_score is not None else None,
            "thermal_score": round(thermal_score, 1),
            "yield_bm_score": round(yield_bm_score, 1),
            "throughput_score": round(throughput_score, 1),
            "moisture_mean_pct": round(m_mean, 3),
            "moisture_std_pct": round(m_std, 3),
            "moisture_min_pct": round(m_min, 2),
            "moisture_max_pct": round(m_max, 2),
            "over16_hours": over16_hrs,
            "in_golden_band_pct": round(in_gold_band_pct, 1),
            "salt_mean_pct": round(s_mean, 3) if s_mean is not None else None,
            "color_mean": round(c_mean, 2) if c_mean is not None else None,
            "butter_temp_mean_c": round(bt_mean, 2),
            "bm_fat_pct": round(bm_fat, 3) if bm_fat is not None else None,
            "power_kwh_per_t": round(float(g["power_kwh_per_t_butter"].dropna().iloc[0]), 1)
            if g["power_kwh_per_t_butter"].notna().any()
            else None,
            "inlet_temp_mean_c": round(float(g["inlet_temp_c"].mean()), 2),
            "cream_flow_mean_kg_hr": round(flow_mean, 0),
            "churn_rpm_mean": round(float(g["churn_rpm"].mean()), 0),
            "churn_amps_mean": round(float(g["churn_amps"].mean()), 2),
            "work1_rpm_mean": round(float(g["work1_rpm"].mean()), 1),
            "work1_amps_mean": round(float(g["work1_amps"].mean()), 2),
            "work2_rpm_mean": round(float(g["work2_rpm"].mean()), 1),
            "work2_amps_mean": round(float(g["work2_amps"].mean()), 2),
            "vacuum_mean_bar": round(float(g["vacuum_bar"].mean()), 3),
            "bm_circ_temp_mean_c": round(float(g["bm_circ_temp_c"].mean()), 2),
            "wash_water_temp_mean_c": round(float(g["wash_water_temp_c"].mean()), 2),
            "moisture_pump_mean_pct": round(float(g["moisture_pump_pct"].mean()), 1)
            if g["moisture_pump_pct"].notna().any()
            else None,
            "crt_fat_pct": round(float(g["crt_fat_pct"].mean()), 2) if g["crt_fat_pct"].notna().any() else None,
            "crt_ageing_hrs": round(float(g["crt_ageing_hrs"].mean()), 1) if g["crt_ageing_hrs"].notna().any() else None,
            "scada_chilled_supply_c": round(float(g["scada_chilled_supply_c"].mean()), 2)
            if g["scada_chilled_supply_c"].notna().any()
            else None,
            "scada_making_room_c": round(float(g["scada_making_room_c"].mean()), 1)
            if g["scada_making_room_c"].notna().any()
            else None,
            "rpm_per_flow_mean": round(float((g["churn_rpm"] / g["cream_flow_kg_hr"]).mean()), 4),
        })

        hourly_traces[batch_id] = [
            {
                "t": float(r["time_raw"]),
                "moist": round(float(r["moisture_pct"]), 2) if pd.notna(r["moisture_pct"]) else None,
                "btemp": round(float(r["butter_temp_c"]), 2) if pd.notna(r["butter_temp_c"]) else None,
                "flow": round(float(r["cream_flow_kg_hr"]), 0) if pd.notna(r["cream_flow_kg_hr"]) else None,
                "rpm": round(float(r["churn_rpm"]), 0) if pd.notna(r["churn_rpm"]) else None,
                "pump": round(float(r["moisture_pump_pct"]), 1) if pd.notna(r["moisture_pump_pct"]) else None,
                "salt": round(float(r["salt_pct"]), 2) if pd.notna(r["salt_pct"]) else None,
            }
            for _, r in g.iterrows()
        ]

    df_b = pd.DataFrame(batches).sort_values("golden_score", ascending=False).reset_index(drop=True)
    return df_b, hourly_traces


def extract_golden_envelopes(clean, df_batches):
    """
    Extract recommended Golden Operating Envelopes (p20-p80 of Top 20% Golden Batches)
    vs Plant Observed Range (p5-p95) and Plant Median for each (Product, Line) regime.
    """
    param_meta = [
        ("inlet_temp_c", "Cream Inlet Temp", "°C", 2),
        ("cream_flow_kg_hr", "Cream Flow Rate", "kg/hr", 0),
        ("churn_rpm", "Churning Speed", "RPM", 0),
        ("work1_rpm", "Working-1 Speed", "RPM", 0),
        ("vacuum_bar", "Vacuum Pressure", "bar", 2),
        ("bm_circ_temp_c", "BM Circulation Temp", "°C", 1),
        ("wash_water_temp_c", "Wash Water Temp", "°C", 1),
        ("moisture_pump_pct", "Moisture / Brine Pump", "%", 1),
        ("scada_chilled_supply_c", "SCADA Chilled Water", "°C", 2),
        ("crt_fat_pct", "CRT Cream Fat", "%", 1),
    ]

    envelope_rows = []
    for prod in ["TB", "WB"]:
        for ln in ["L1", "L2"]:
            b_sub = df_batches[(df_batches["product_type"] == prod) & (df_batches["line"] == ln)]
            if len(b_sub) < 6:
                continue
            cutoff = b_sub["golden_score"].quantile(0.78)
            golden_ids = set(b_sub[b_sub["golden_score"] >= cutoff]["batch_id"])

            h_sub = clean[(clean["product_type"] == prod) & (clean["line"] == ln)].copy()
            h_sub["batch_id"] = h_sub["date"] + "_" + h_sub["line"] + "_" + h_sub["product_type"]
            # Also require the individual hour to be inside safe golden moisture [15.85, 15.96]
            h_gold = h_sub[
                h_sub["batch_id"].isin(golden_ids)
                & (h_sub["moisture_pct"] >= 15.85)
                & (h_sub["moisture_pct"] <= 15.96)
            ]
            if len(h_gold) < 15:
                h_gold = h_sub[(h_sub["moisture_pct"] >= 15.85) & (h_sub["moisture_pct"] <= 15.96)]

            for col, label, unit, dec in param_meta:
                if prod == "WB" and col == "moisture_pump_pct" and h_sub[col].notna().sum() < 15:
                    continue
                s_all = h_sub[col].dropna()
                s_gold = h_gold[col].dropna()
                if len(s_all) < 15 or len(s_gold) < 10:
                    continue
                envelope_rows.append({
                    "product_type": prod,
                    "line": ln,
                    "regime": f"{prod}_{ln}",
                    "param": col,
                    "label": label,
                    "unit": unit,
                    "decimals": dec,
                    "plant_p5": round(float(s_all.quantile(0.05)), dec),
                    "plant_median": round(float(s_all.median()), dec),
                    "plant_p95": round(float(s_all.quantile(0.95)), dec),
                    "golden_low": round(float(s_gold.quantile(0.20)), dec),
                    "golden_target": round(float(s_gold.median()), dec),
                    "golden_high": round(float(s_gold.quantile(0.80)), dec),
                    "compliance_pct": round(
                        float(((s_all >= s_gold.quantile(0.20)) & (s_all <= s_gold.quantile(0.80))).mean() * 100.0),
                        1,
                    ),
                })

    return pd.DataFrame(envelope_rows)


def main():
    df = pd.read_csv(os.path.join(OUT_DIR, "cbmm_hourly_enriched.csv"))
    daily = pd.read_csv(os.path.join(OUT_DIR, "daily_plant_master.csv"))
    hygiene = pd.read_csv(os.path.join(OUT_DIR, "data_hygiene_flags.csv"))

    clean = df[~df["is_quarantined"]].copy()
    clean["is_line1"] = (clean["line"] == "L1").astype(float)
    clean["is_tb"] = (clean["product_type"] == "TB").astype(float)
    clean["rpm_per_flow"] = clean["churn_rpm"] / clean["cream_flow_kg_hr"].where(clean["cream_flow_kg_hr"] > 100)
    clean["amps_per_flow"] = clean["churn_amps"] / (clean["cream_flow_kg_hr"].where(clean["cream_flow_kg_hr"] > 100) / 1000.0)
    clean["work_rpm_ratio"] = clean["work1_rpm"] / clean["work2_rpm"].where(clean["work2_rpm"] > 1)

    # 1. Score & Rank Multi-Hour Production Batches
    df_batches, hourly_traces = score_batches(clean)
    df_batches.to_csv(os.path.join(OUT_DIR, "batch_scores.csv"), index=False)

    print(f"Scored {len(df_batches)} multi-hour batches: TB={(df_batches['product_type']=='TB').sum()}, WB={(df_batches['product_type']=='WB').sum()}")
    for prod in ["TB", "WB"]:
        sub = df_batches[df_batches["product_type"] == prod]
        print(f"\n=== TOP 5 GOLDEN BATCHES ({prod}) ===")
        cols = ["batch_id", "batch_code", "hours_run", "golden_score", "moisture_mean_pct", "moisture_std_pct", "butter_temp_mean_c", "bm_fat_pct", "cream_flow_mean_kg_hr"]
        print(sub[cols].head(5).to_string(index=False))
        print(f"=== BOTTOM 3 BATCHES ({prod}) ===")
        print(sub[cols].tail(3).to_string(index=False))

    # 2. Cross-Validated ML Algorithm Benchmark (Strictly Controllable + Upstream Inputs!)
    hourly_features_tb = [
        "is_line1",
        "inlet_temp_c",
        "cream_flow_kg_hr",
        "churn_rpm",
        "churn_amps",
        "work1_rpm",
        "work1_amps",
        "work2_rpm",
        "work2_amps",
        "vacuum_bar",
        "bm_circ_temp_c",
        "wash_water_temp_c",
        "moisture_pump_pct",
        "crt_fat_pct",
        "crt_ageing_hrs",
        "scada_chilled_supply_c",
        "scada_making_room_c",
        "rpm_per_flow",
        "amps_per_flow",
    ]

    all_bench_rows = []
    feature_importances = {}
    decision_rules = {}

    # Task A: Hourly Butter Exit Temp (All Clean Runs)
    res_bt, best_bt, fi_bt, _, cart_bt = date_grouped_cv_benchmark(clean, hourly_features_tb, "butter_temp_c")
    for r in res_bt:
        r["task_label"] = "Hourly Butter Exit Temp (°C)"
    all_bench_rows.extend(res_bt)
    feature_importances["butter_temp_c"] = fi_bt
    decision_rules["butter_temp_c"] = cart_bt.export_rules(hourly_features_tb)[:4]

    # Task B: Hourly Moisture % (Table Butter)
    tb_clean = clean[clean["product_type"] == "TB"]
    res_m, best_m, fi_m, _, cart_m = date_grouped_cv_benchmark(tb_clean, hourly_features_tb, "moisture_pct")
    for r in res_m:
        r["task_label"] = "Hourly Moisture % (Table Butter)"
    all_bench_rows.extend(res_m)
    feature_importances["moisture_pct_tb"] = fi_m
    decision_rules["moisture_pct_tb"] = cart_m.export_rules(hourly_features_tb)[:4]

    # Task C: Batch Composite Golden Score (Predicting Overall Batch Performance from Controllable Settings)
    batch_feats = [
        "inlet_temp_mean_c",
        "cream_flow_mean_kg_hr",
        "churn_rpm_mean",
        "churn_amps_mean",
        "work1_rpm_mean",
        "work1_amps_mean",
        "work2_amps_mean",
        "vacuum_mean_bar",
        "bm_circ_temp_mean_c",
        "wash_water_temp_mean_c",
        "moisture_pump_mean_pct",
        "crt_fat_pct",
        "crt_ageing_hrs",
        "scada_chilled_supply_c",
        "scada_making_room_c",
        "rpm_per_flow_mean",
    ]
    df_b_ml = df_batches.copy()
    df_b_ml["is_line1"] = (df_b_ml["line"] == "L1").astype(float)
    df_b_ml["is_tb"] = (df_b_ml["product_type"] == "TB").astype(float)
    b_feat_all = ["is_line1", "is_tb"] + batch_feats
    res_gs, best_gs, fi_gs, _, cart_gs = date_grouped_cv_benchmark(df_b_ml, b_feat_all, "golden_score")
    for r in res_gs:
        r["task_label"] = "Batch Composite Golden Score (0-100)"
    all_bench_rows.extend(res_gs)
    feature_importances["golden_score"] = fi_gs
    decision_rules["golden_score"] = cart_gs.export_rules(b_feat_all)[:4]

    # Task D: Daily Physical Yield Loss - Buttermilk Fat %
    cbmm_day = (
        clean.groupby("date", as_index=False)
        .agg(
            inlet_temp_c=("inlet_temp_c", "mean"),
            cream_flow_kg_hr=("cream_flow_kg_hr", "mean"),
            churn_rpm=("churn_rpm", "mean"),
            churn_amps=("churn_amps", "mean"),
            work1_rpm=("work1_rpm", "mean"),
            bm_circ_temp_c=("bm_circ_temp_c", "mean"),
            wash_water_temp_c=("wash_water_temp_c", "mean"),
            crt_ageing_hrs=("crt_ageing_hrs", "mean"),
            rpm_per_flow=("rpm_per_flow", "mean"),
        )
    )
    d_ml = daily[daily["total_butter_kg"] > 1000].merge(cbmm_day, on="date", how="inner")
    day_feats = [
        "inlet_temp_c",
        "cream_flow_kg_hr",
        "churn_rpm",
        "churn_amps",
        "work1_rpm",
        "bm_circ_temp_c",
        "wash_water_temp_c",
        "cream_fat_pct_daily",
        "crt_ageing_hrs",
        "rpm_per_flow",
        "scada_chilled_supply_mean_c",
        "total_butter_kg",
    ]
    res_bm, best_bm, fi_bm, _, _ = date_grouped_cv_benchmark(d_ml, day_feats, "bm_fat_pct")
    for r in res_bm:
        r["task_label"] = "Daily Buttermilk Fat Loss (%)"
    all_bench_rows.extend(res_bm)
    feature_importances["bm_fat_pct"] = fi_bm

    df_bench = pd.DataFrame(all_bench_rows)
    df_bench.to_csv(os.path.join(OUT_DIR, "ml_benchmark.csv"), index=False)

    print("\n=== 5-FOLD DATE-GROUPED ML ALGORITHM BENCHMARK ===")
    print(df_bench[["task_label", "model", "n_samples", "cv_r2", "cv_rmse", "cv_mae", "oot_rmse"]].to_string(index=False))

    # 3. Extract Golden Operating Envelopes
    df_env = extract_golden_envelopes(clean, df_batches)
    df_env.to_csv(os.path.join(OUT_DIR, "golden_envelopes.csv"), index=False)
    print(f"\nExtracted {len(df_env)} Golden Operating Envelope gauges across TB/WB x L1/L2")

    # 4. Train Browser What-If Simulator Trees (8 intuitive sliders)
    sim_features = [
        "is_line1",
        "inlet_temp_c",
        "cream_flow_kg_hr",
        "churn_rpm",
        "work1_rpm",
        "vacuum_bar",
        "wash_water_temp_c",
        "moisture_pump_pct",
        "scada_chilled_supply_c",
    ]
    sim_payload = serialize_gbt_or_rf_simulator(clean, sim_features)

    # 5. Build Binned Empirical Trend Curves for Charts & Export Complete JSON Payload
    tb_top5 = df_batches[df_batches["product_type"] == "TB"].head(5).to_dict("records")
    tb_bot5 = df_batches[df_batches["product_type"] == "TB"].tail(5).sort_values("golden_score").to_dict("records")
    wb_top5 = df_batches[df_batches["product_type"] == "WB"].head(5).to_dict("records")
    wb_bot5 = df_batches[df_batches["product_type"] == "WB"].tail(5).sort_values("golden_score").to_dict("records")

    keep_trace_ids = {b["batch_id"] for b in (tb_top5 + tb_bot5 + wb_top5 + wb_bot5)}
    selected_traces = {bid: hourly_traces[bid] for bid in keep_trace_ids if bid in hourly_traces}

    # Quantified Plant Baseline vs Golden Benchmark KPIs
    tot_butter_4m_mt = float(daily["total_butter_kg"].sum() / 1000.0)
    annual_butter_mt = tot_butter_4m_mt * (365.0 / 122.0)
    tot_bm_4m_kg = float(daily["bm_qty_kg"].sum())
    annual_bm_kg = tot_bm_4m_kg * (365.0 / 122.0)

    plant_moist_mean = float(clean["moisture_pct"].mean())
    gold_moist_mean = float(df_batches.head(15)["moisture_mean_pct"].mean())
    moist_gain_pct_pts = max(0.0, min(15.91, gold_moist_mean) - plant_moist_mean)
    # Extra butter yield / fat saved (MT/yr) from safely closing the moisture gap
    fat_saved_from_moisture_mt = annual_butter_mt * (moist_gain_pct_pts / 100.0)

    plant_bm_fat_med = float(daily[daily["total_butter_kg"] > 1000]["bm_fat_pct"].median())
    gold_bm_fat_med = float(daily[daily["total_butter_kg"] > 1000]["bm_fat_pct"].quantile(0.25))
    bm_fat_recovered_mt = (annual_bm_kg * ((plant_bm_fat_med - gold_bm_fat_med) / 100.0)) / 1000.0

    # Conservative ₹520/kg industrial milkfat valuation (~₹5.2 Lakh per MT)
    inr_per_mt_fat = 520_000.0
    total_fat_opportunity_mt = fat_saved_from_moisture_mt + bm_fat_recovered_mt
    estimated_annual_inr_cr = (total_fat_opportunity_mt * inr_per_mt_fat) / 1e7

    # Binned empirical driver curves for UI charts
    def binned_curve(df_in, xcol, ycol, q=6):
        s = df_in[[xcol, ycol]].dropna()
        s["bin"] = pd.qcut(s[xcol], q=q, duplicates="drop")
        grp = s.groupby("bin", observed=True).agg(x=(xcol, "median"), y=(ycol, "mean"), n=(ycol, "count")).reset_index(drop=True)
        return [{"x": round(float(r["x"]), 3), "y": round(float(r["y"]), 3), "n": int(r["n"])} for _, r in grp.iterrows()]

    driver_curves = {
        "pump_vs_moisture_tb": binned_curve(tb_clean, "moisture_pump_pct", "moisture_pct", q=6),
        "flow_vs_moisture_tb": binned_curve(tb_clean, "cream_flow_kg_hr", "moisture_pct", q=6),
        "rpm_flow_vs_btemp": binned_curve(clean, "rpm_per_flow", "butter_temp_c", q=6),
        "chilled_vs_moisture_wb": binned_curve(clean[clean["product_type"] == "WB"], "scada_chilled_supply_c", "moisture_pct", q=5),
        "rpm_flow_vs_bm_fat": binned_curve(d_ml, "rpm_per_flow", "bm_fat_pct", q=5),
        "ageing_vs_bm_fat": binned_curve(d_ml, "crt_ageing_hrs", "bm_fat_pct", q=5),
    }

    # Moisture distribution histogram (15.40 to 16.20)
    bins = np.arange(15.45, 16.16, 0.05)
    m_vals = clean["moisture_pct"].dropna().clip(15.45, 16.149)
    hist_counts, hist_edges = np.histogram(m_vals, bins=bins)
    moisture_hist = [
        {
            "bin": f"{hist_edges[i]:.2f}-{hist_edges[i+1]:.2f}",
            "mid": round(float((hist_edges[i] + hist_edges[i + 1]) / 2), 3),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    payload = {
        "meta": {
            "plant": "Banas-III Butter Plant (Palanpur)",
            "date_range": f"{clean['date'].min()} to {clean['date'].max()}",
            "total_days_daily": int(len(daily)),
            "cbmm_days": 113,
            "hourly_rows_total": int(len(df)),
            "hourly_rows_clean": int(len(clean)),
            "hourly_rows_quarantined": int(df["is_quarantined"].sum()),
            "scada_matched_hours": int(clean["scada_chilled_supply_c"].notna().sum()),
            "total_batches_scored": int(len(df_batches)),
            "tb_batches": int((df_batches["product_type"] == "TB").sum()),
            "wb_batches": int((df_batches["product_type"] == "WB").sum()),
        },
        "kpis": {
            "butter_4m_mt": round(tot_butter_4m_mt, 1),
            "annualized_butter_mt": round(annual_butter_mt, 0),
            "plant_moisture_mean_pct": round(plant_moist_mean, 3),
            "golden_moisture_mean_pct": round(min(15.91, gold_moist_mean), 3),
            "hours_in_golden_band_pct": round(
                float(((clean["moisture_pct"] >= 15.85) & (clean["moisture_pct"] <= 15.95)).mean() * 100.0), 1
            ),
            "over16_excursion_hours": int(clean["over_16_moisture_excursion"].sum()),
            "plant_bm_fat_median_pct": round(plant_bm_fat_med, 3),
            "golden_bm_fat_target_pct": round(gold_bm_fat_med, 3),
            "bm_fat_lost_4m_kg": round(float(daily["bm_fat_kg"].sum()), 0),
            "plant_power_median_kwh_t": round(float(daily["power_kwh_per_t_butter"].median()), 1),
            "golden_power_p25_kwh_t": round(float(daily["power_kwh_per_t_butter"].quantile(0.25)), 1),
            "fat_saved_moisture_mt_yr": round(fat_saved_from_moisture_mt, 1),
            "fat_saved_bm_mt_yr": round(bm_fat_recovered_mt, 1),
            "total_fat_saved_mt_yr": round(total_fat_opportunity_mt, 1),
            "estimated_annual_savings_inr_cr": round(estimated_annual_inr_cr, 2),
            "line1_golden_band_pct": round(
                float(
                    (
                        (clean[clean["line"] == "L1"]["moisture_pct"] >= 15.85)
                        & (clean[clean["line"] == "L1"]["moisture_pct"] <= 15.95)
                    ).mean()
                    * 100.0
                ),
                1,
            ),
            "line2_golden_band_pct": round(
                float(
                    (
                        (clean[clean["line"] == "L2"]["moisture_pct"] >= 15.85)
                        & (clean[clean["line"] == "L2"]["moisture_pct"] <= 15.95)
                    ).mean()
                    * 100.0
                ),
                1,
            ),
            "line1_btemp_med_c": round(float(clean[clean["line"] == "L1"]["butter_temp_c"].median()), 2),
            "line2_btemp_med_c": round(float(clean[clean["line"] == "L2"]["butter_temp_c"].median()), 2),
        },
        "leaderboards": {
            "tb_top5": tb_top5,
            "tb_bottom5": tb_bot5,
            "wb_top5": wb_top5,
            "wb_bottom5": wb_bot5,
            "all_batches": df_batches[
                [
                    "batch_id",
                    "date",
                    "line",
                    "product_type",
                    "batch_code",
                    "hours_run",
                    "golden_score",
                    "moisture_mean_pct",
                    "moisture_std_pct",
                    "butter_temp_mean_c",
                    "bm_fat_pct",
                    "cream_flow_mean_kg_hr",
                    "over16_hours",
                ]
            ].to_dict("records"),
        },
        "hourly_traces": selected_traces,
        "moisture_histogram": moisture_hist,
        "driver_curves": driver_curves,
        "envelopes": df_env.to_dict("records"),
        "ml_benchmark": all_bench_rows,
        "feature_importances": feature_importances,
        "decision_rules": decision_rules,
        "hygiene_flags": hygiene.to_dict("records"),
        "simulator": sim_payload,
    }

    with open(os.path.join(OUT_DIR, "golden_batch_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nExported golden_batch_results.json ({os.path.getsize(os.path.join(OUT_DIR, 'golden_batch_results.json'))/1024:.1f} KB)")
    print(f"Estimated Annual Recoverable Yield/Fat: {total_fat_opportunity_mt:.1f} MT/yr (~₹{estimated_annual_inr_cr:.2f} Cr/yr)")


if __name__ == "__main__":
    main()
