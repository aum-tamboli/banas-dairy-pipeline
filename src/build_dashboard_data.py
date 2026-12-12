#!/usr/bin/env python3
"""
Step 4B prep: Build compact dashboard_data.json including:
  - All existing KPIs, batches, impact curves, envelopes, benchmark, hygiene
  - Real out-of-fold Predicted-vs-Actual points for ALL 4 algorithms across all 4 tasks
  - Embedded Data Directory (full batch_scores, golden_envelopes, ml_benchmark,
    daily_plant_master, data_hygiene_flags, plus representative previews of cbmm_hourly & crt_batches)
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/aum/Walm/pipeline")
from ml_models import (
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    RidgeRegressor,
)

D = "/home/aum/Walm/data_processed"


def r(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), d)


def spearman(a, b):
    p = pd.concat([a, b], axis=1).dropna()
    if len(p) < 30 or p.iloc[:, 0].nunique() < 4:
        return None
    return r(p.iloc[:, 0].rank().corr(p.iloc[:, 1].rank()), 2)


def curve(df, x, y, q=6):
    s = df[[x, y]].dropna()
    if len(s) < 40 or s[x].nunique() < 4:
        return None
    s = s.copy()
    s["b"] = pd.qcut(s[x], q=q, duplicates="drop")
    g = s.groupby("b", observed=True).agg(x=(x, "median"), y=(y, "mean"), n=(y, "count"))
    g = g[g["n"] >= 8]
    if len(g) < 3:
        return None
    return [[r(a, 3), r(b, 3)] for a, b in zip(g["x"], g["y"])]


def oof_predictions_4models(df_sub, feat_cols, target_col, max_points=180, dec=2):
    """Compute real 5-fold date-grouped out-of-fold predictions for all 4 algorithms."""
    sub = df_sub.dropna(subset=[target_col]).sort_values("date").reset_index(drop=True)
    X = sub[feat_cols].to_numpy(dtype=float)
    y = sub[target_col].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()
    uniq_dates = sorted(sub["date"].unique())
    fold_of = {d: i % 5 for i, d in enumerate(uniq_dates)}
    folds = np.array([fold_of[d] for d in dates])

    def mk():
        return [
            ("rf", RandomForestRegressor(n_estimators=60, max_depth=7, min_samples_leaf=max(4, len(sub) // 80), max_features_frac=0.6, random_state=42)),
            ("gbt", GradientBoostingRegressor(n_estimators=80, learning_rate=0.05, max_depth=3, min_samples_leaf=max(5, len(sub) // 65), subsample=0.8, max_features_frac=0.7, l2_leaf=6.0, random_state=42)),
            ("ridge", RidgeRegressor(alpha=25.0)),
            ("cart", DecisionTreeRegressor(max_depth=4, min_samples_leaf=max(6, len(sub) // 45), random_state=42)),
        ]

    oofs = {k: np.zeros(len(y), dtype=float) for k in ["rf", "gbt", "ridge", "cart"]}
    for k in range(5):
        vm = folds == k
        tm = ~vm
        for name, mdl in mk():
            mdl.fit(X[tm], y[tm])
            oofs[name][vm] = mdl.predict(X[vm])

    # Evenly sample up to max_points sorted by actual value so the scatter covers full range cleanly
    idx = np.arange(len(y))
    if len(y) > max_points:
        order = np.argsort(y)
        pick = np.linspace(0, len(y) - 1, max_points).astype(int)
        idx = order[pick]

    pts = [
        [r(y[i], dec), r(oofs["rf"][i], dec), r(oofs["gbt"][i], dec), r(oofs["ridge"][i], dec), r(oofs["cart"][i], dec)]
        for i in idx
    ]
    return pts


def df_to_compact(df, cols, round_map=None):
    round_map = round_map or {}
    out_rows = []
    for _, row in df[cols].iterrows():
        rr = []
        for col in cols:
            v = row[col]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                rr.append(None)
            elif isinstance(v, (int, np.integer)):
                rr.append(int(v))
            elif isinstance(v, (float, np.floating)):
                rr.append(round(float(v), round_map.get(col, 2)))
            else:
                rr.append(str(v))
        out_rows.append(rr)
    return out_rows


def main():
    h = pd.read_csv(os.path.join(D, "cbmm_hourly_enriched.csv"))
    daily = pd.read_csv(os.path.join(D, "daily_plant_master.csv"))
    batches = pd.read_csv(os.path.join(D, "batch_scores.csv"))
    env = pd.read_csv(os.path.join(D, "golden_envelopes.csv"))
    bench = pd.read_csv(os.path.join(D, "ml_benchmark.csv"))
    hyg = pd.read_csv(os.path.join(D, "data_hygiene_flags.csv"))
    crt = pd.read_csv(os.path.join(D, "crt_batches.csv"))
    full = json.load(open(os.path.join(D, "golden_batch_results.json")))

    c = h[~h["is_quarantined"]].copy()
    c["is_line1"] = (c["line"] == "L1").astype(float)
    c["rpm_per_flow"] = c["churn_rpm"] / c["cream_flow_kg_hr"].where(c["cream_flow_kg_hr"] > 100)
    c["amps_per_flow"] = c["churn_amps"] / (c["cream_flow_kg_hr"].where(c["cream_flow_kg_hr"] > 100) / 1000.0)
    tb = c[c["product_type"] == "TB"]

    # Daily table with daily-mean CBMM params + per-line-day throughput
    dmean = c.groupby("date", as_index=False).agg(
        inlet_temp_c=("inlet_temp_c", "mean"),
        cream_flow_kg_hr=("cream_flow_kg_hr", "mean"),
        churn_rpm=("churn_rpm", "mean"),
        churn_amps=("churn_amps", "mean"),
        rpm_per_flow=("rpm_per_flow", "mean"),
        work1_rpm=("work1_rpm", "mean"),
        vacuum_bar=("vacuum_bar", "mean"),
        bm_circ_temp_c=("bm_circ_temp_c", "mean"),
        wash_water_temp_c=("wash_water_temp_c", "mean"),
        moisture_pump_pct=("moisture_pump_pct", "mean"),
        scada_chilled_supply_c=("scada_chilled_supply_c", "mean"),
        crt_fat_pct=("crt_fat_pct", "mean"),
        crt_ageing_hrs=("crt_ageing_hrs", "mean"),
    )
    dd = daily[daily["total_butter_kg"] > 1000].merge(dmean, on="date", how="inner")

    ld = c.groupby(["date", "line"], as_index=False).agg(
        inlet_temp_c=("inlet_temp_c", "mean"),
        cream_flow_kg_hr=("cream_flow_kg_hr", "mean"),
        churn_rpm=("churn_rpm", "mean"),
        rpm_per_flow=("rpm_per_flow", "mean"),
        work1_rpm=("work1_rpm", "mean"),
        vacuum_bar=("vacuum_bar", "mean"),
        bm_circ_temp_c=("bm_circ_temp_c", "mean"),
        wash_water_temp_c=("wash_water_temp_c", "mean"),
        moisture_pump_pct=("moisture_pump_pct", "mean"),
        scada_chilled_supply_c=("scada_chilled_supply_c", "mean"),
        crt_fat_pct=("crt_fat_pct", "mean"),
        crt_ageing_hrs=("crt_ageing_hrs", "mean"),
        line_mt_per_hr=("line_mt_per_hr", "first"),
    )
    ld = ld[(ld["line_mt_per_hr"] > 0.3) & (ld["line_mt_per_hr"] < 3.5)]

    params = [
        "inlet_temp_c", "cream_flow_kg_hr", "churn_rpm", "rpm_per_flow",
        "work1_rpm", "vacuum_bar", "bm_circ_temp_c", "wash_water_temp_c",
        "moisture_pump_pct", "scada_chilled_supply_c", "crt_fat_pct", "crt_ageing_hrs",
    ]
    targets = {
        "moisture": (tb, "moisture_pct"),
        "btemp": (c, "butter_temp_c"),
        "salt": (tb, "salt_pct"),
        "bmfat": (dd, "bm_fat_pct"),
        "thru": (ld, "line_mt_per_hr"),
        "power": (dd, "power_kwh_per_t_butter"),
    }

    impact, curves = {}, {}
    for p in params:
        impact[p], curves[p] = {}, {}
        for tk, (df, tcol) in targets.items():
            if p not in df.columns:
                continue
            impact[p][tk] = spearman(df[p], df[tcol])
            q = 6 if tk in ("moisture", "btemp", "salt") else 5
            cv = curve(df, p, tcol, q=q)
            if cv:
                curves[p][tk] = cv
        s = c[p].dropna()
        curves[p]["_range"] = [r(s.quantile(0.05), 3), r(s.median(), 3), r(s.quantile(0.95), 3)]

    def bpack(row):
        g = c[(c["date"] == row["date"]) & (c["line"] == row["line"]) & (c["product_type"] == row["product_type"])].sort_values("excel_row")
        trace = [
            [r(t, 1), r(m, 2), r(bt, 2), r(f, 0)]
            for t, m, bt, f in zip(g["time_raw"], g["moisture_pct"], g["butter_temp_c"], g["cream_flow_kg_hr"])
        ]
        keys = [
            "batch_id", "date", "line", "product_type", "batch_code", "hours_run", "golden_score",
            "moisture_score", "salt_color_score", "thermal_score", "yield_bm_score", "throughput_score",
            "moisture_mean_pct", "moisture_std_pct", "moisture_max_pct", "over16_hours", "in_golden_band_pct",
            "salt_mean_pct", "color_mean", "butter_temp_mean_c", "bm_fat_pct", "cream_flow_mean_kg_hr",
            "inlet_temp_mean_c", "churn_rpm_mean", "moisture_pump_mean_pct", "wash_water_temp_mean_c",
        ]
        out = {}
        for k in keys:
            v = row[k]
            if isinstance(v, (float, np.floating)):
                out[k] = None if np.isnan(v) else round(float(v), 3)
            elif isinstance(v, (np.integer,)):
                out[k] = int(v)
            else:
                out[k] = v
        out["trace"] = trace
        return out

    lb, compare = {}, {}
    for prod in ["TB", "WB"]:
        sub = batches[batches["product_type"] == prod].sort_values("golden_score", ascending=False)
        lb[prod] = {
            "top": [bpack(rw) for _, rw in sub.head(5).iterrows()],
            "bottom": [bpack(rw) for _, rw in sub.tail(3).iloc[::-1].iterrows()],
            "scores": [round(float(x), 1) for x in sub["golden_score"]],
        }
        n10 = max(5, int(len(sub) * 0.15))
        top, bot = sub.head(n10), sub.tail(n10)
        cmp_cols = [
            ("moisture_mean_pct", 3), ("moisture_std_pct", 3), ("butter_temp_mean_c", 2), ("bm_fat_pct", 3),
            ("cream_flow_mean_kg_hr", 0), ("inlet_temp_mean_c", 2), ("churn_rpm_mean", 0),
            ("rpm_per_flow_mean", 4), ("wash_water_temp_mean_c", 2), ("power_kwh_per_t", 1),
        ]
        compare[prod] = {
            "n": n10,
            "rows": [[col, r(top[col].mean(), d), r(bot[col].mean(), d)] for col, d in cmp_cols],
            "l1_share_top": r((top["line"] == "L1").mean() * 100, 0),
            "l1_share_bot": r((bot["line"] == "L1").mean() * 100, 0),
        }

    lines = {}
    for ln in ["L1", "L2"]:
        g = c[c["line"] == ln]
        m = g["moisture_pct"].dropna()
        ldl = ld[ld["line"] == ln]
        lines[ln] = {
            "hours": int(len(g)),
            "flow_med": r(g["cream_flow_kg_hr"].median(), 0),
            "btemp_med": r(g["butter_temp_c"].median(), 2),
            "moist_mean": r(m.mean(), 3),
            "gold_pct": r(((m >= 15.85) & (m <= 15.95)).mean() * 100, 1),
            "mt_hr_med": r(ldl["line_mt_per_hr"].median(), 2),
            "avg_score": r(batches[batches["line"] == ln]["golden_score"].mean(), 1),
        }

    bins = np.round(np.arange(15.45, 16.151, 0.05), 2)
    hist = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        last = i == len(bins) - 2
        s = c["moisture_pct"].dropna().clip(15.45, 16.149)
        cnt = int(((s >= lo) & ((s < hi) if not last else (s <= hi + 1))).sum())
        hist.append([r(lo, 2), cnt])

    monthly = []
    for mth, g in c.groupby("month"):
        m = g["moisture_pct"].dropna()
        dm = daily[daily["date"].str.startswith(mth)]
        monthly.append({
            "m": mth,
            "moist": r(m.mean(), 3),
            "gold": r(((m >= 15.85) & (m <= 15.95)).mean() * 100, 1),
            "btemp": r(g["butter_temp_c"].median(), 2),
            "butter_mt": r(dm["total_butter_kg"].sum() / 1000, 0),
            "bmfat": r(dm[dm["total_butter_kg"] > 1000]["bm_fat_pct"].median(), 3),
        })

    env_out = [
        [e["regime"], e["param"], e["label"], e["unit"], int(e["decimals"]), e["plant_p5"], e["plant_median"],
         e["plant_p95"], e["golden_low"], e["golden_target"], e["golden_high"], e["compliance_pct"]]
        for _, e in env.iterrows()
    ]

    bench_out = [
        [b["task_label"], b["model"], int(b["n_samples"]), r(b["cv_r2"], 3), r(b["cv_mae"], 3), r(b["oot_mae"], 3), r(b["cv_rmse"], 3)]
        for _, b in bench.iterrows()
    ]

    fi = {}
    for k in ["butter_temp_c", "golden_score", "moisture_pct_tb"]:
        items = sorted(full["feature_importances"][k].items(), key=lambda x: -x[1])[:7]
        fi[k] = [[a, round(b, 3)] for a, b in items]

    # Real Out-of-Fold Predicted vs Actual points for ALL 4 algorithms across all 4 tasks!
    hourly_feats = [
        "is_line1", "inlet_temp_c", "cream_flow_kg_hr", "churn_rpm", "churn_amps",
        "work1_rpm", "work1_amps", "work2_rpm", "work2_amps", "vacuum_bar",
        "bm_circ_temp_c", "wash_water_temp_c", "moisture_pump_pct", "crt_fat_pct",
        "crt_ageing_hrs", "scada_chilled_supply_c", "scada_making_room_c",
        "rpm_per_flow", "amps_per_flow",
    ]
    b_ml = batches.copy()
    b_ml["is_line1"] = (b_ml["line"] == "L1").astype(float)
    b_ml["is_tb"] = (b_ml["product_type"] == "TB").astype(float)
    batch_feats = [
        "is_line1", "is_tb", "inlet_temp_mean_c", "cream_flow_mean_kg_hr", "churn_rpm_mean",
        "churn_amps_mean", "work1_rpm_mean", "work1_amps_mean", "work2_amps_mean",
        "vacuum_mean_bar", "bm_circ_temp_mean_c", "wash_water_temp_mean_c",
        "moisture_pump_mean_pct", "crt_fat_pct", "crt_ageing_hrs",
        "scada_chilled_supply_c", "scada_making_room_c", "rpm_per_flow_mean",
    ]
    day_feats = [
        "inlet_temp_c", "cream_flow_kg_hr", "churn_rpm", "churn_amps", "work1_rpm",
        "bm_circ_temp_c", "wash_water_temp_c", "cream_fat_pct_daily", "crt_ageing_hrs",
        "rpm_per_flow", "scada_chilled_supply_mean_c", "total_butter_kg",
    ]

    print("Computing real out-of-fold scatter points for all 4 algorithms...")
    algo_scatter = {
        "Hourly Butter Exit Temp (°C)": oof_predictions_4models(c, hourly_feats, "butter_temp_c", max_points=160, dec=2),
        "Batch Composite Golden Score (0-100)": oof_predictions_4models(b_ml, batch_feats, "golden_score", max_points=201, dec=1),
        "Hourly Moisture % (Table Butter)": oof_predictions_4models(tb, hourly_feats, "moisture_pct", max_points=160, dec=3),
        "Daily Buttermilk Fat Loss (%)": oof_predictions_4models(dd, day_feats, "bm_fat_pct", max_points=112, dec=3),
    }

    # Embedded Data Directory (key processed + analysis files right inside the HTML!)
    # 1. batch_scores.csv (ALL 201 rows)
    b_cols = [
        "date", "line", "product_type", "batch_code", "hours_run", "golden_score",
        "moisture_mean_pct", "moisture_std_pct", "over16_hours", "butter_temp_mean_c",
        "bm_fat_pct", "cream_flow_mean_kg_hr", "inlet_temp_mean_c", "churn_rpm_mean",
        "moisture_pump_mean_pct", "salt_mean_pct", "color_mean",
    ]
    b_lbls = [
        "Date", "Line", "Product", "Batch Code", "Hours", "Golden Score",
        "Moisture %", "Wobble σ", ">16% Hrs", "Butter Temp °C",
        "BM Fat %", "Flow kg/h", "Inlet °C", "Churn RPM",
        "Pump %", "Salt %", "Color",
    ]

    # 2. golden_envelopes.csv (ALL 38 rows)
    e_cols = ["regime", "label", "unit", "plant_p5", "plant_median", "plant_p95", "golden_low", "golden_target", "golden_high", "compliance_pct"]
    e_lbls = ["Regime", "Parameter", "Unit", "Plant p5", "Plant Median", "Plant p95", "Golden Low", "Golden Target", "Golden High", "In Zone %"]

    # 3. ml_benchmark.csv (ALL 16 rows)
    m_cols = ["task_label", "model", "n_samples", "cv_r2", "cv_rmse", "cv_mae", "oot_r2", "oot_mae"]
    m_lbls = ["Target Task", "Algorithm", "Samples", "CV R²", "CV RMSE", "CV MAE", "Future R²", "Future MAE"]

    # 4. daily_plant_master.csv (ALL 122 days)
    d_cols = [
        "date", "batch_code_base", "cream_qty_kg", "cream_fat_pct_daily", "total_butter_kg",
        "bm_fat_pct", "bm_fat_kg", "line_mt_per_hr_l1", "line_mt_per_hr_l2",
        "power_kwh_per_t_butter", "steam_kg_per_t_butter", "rolling7d_fat_loss_pct",
    ]
    d_lbls = [
        "Date", "Batch Base", "Cream In kg", "Cream Fat %", "Butter Out kg",
        "BM Fat %", "BM Fat Lost kg", "L1 t/hr", "L2 t/hr",
        "Power kWh/t", "Steam kg/t", "7d Fat Loss %",
    ]

    # 5. data_hygiene_flags.csv (ALL 50 rows)
    hf_cols = ["source_file", "sheet_name", "excel_row", "line", "field", "raw_value", "flag_type", "verification_note"]
    hf_lbls = ["Source File", "Sheet", "Row", "Line", "Field", "Raw Value", "Flag Type", "Verification Note"]

    # 6. cbmm_hourly_enriched.csv (80 key hours: #1 TB, #1 WB, 5 Sep >16% breach, worst TB)
    key_dates = {"2026-11-16", "2026-08-23", "2026-09-05", "2026-09-14"}
    h_sub = h[h["date"].isin(key_dates)].head(80)
    h_cols = [
        "date", "line", "product_type", "time_raw", "inlet_temp_c", "cream_flow_kg_hr",
        "churn_rpm", "work1_rpm", "vacuum_bar", "wash_water_temp_c", "moisture_pump_pct",
        "butter_temp_c", "moisture_pct", "salt_pct", "scada_chilled_supply_c", "is_quarantined",
    ]
    h_lbls = [
        "Date", "Line", "Product", "Time", "Inlet °C", "Flow kg/h",
        "Churn RPM", "Work-1 RPM", "Vacuum bar", "Wash °C", "Pump %",
        "Butter °C", "Moisture %", "Salt %", "SCADA Chilled °C", "Quarantined",
    ]

    # 7. crt_batches.csv (50 representative cream tank records)
    crt_sub = crt.dropna(subset=["crt_fat_pct"]).head(50)
    crt_cols = ["date", "line", "batch_code", "crt_no", "initial_qty_kg", "crt_fat_pct", "crt_snf_pct", "crt_acidity", "crt_temp_c", "crt_ageing_hrs", "status"]
    crt_lbls = ["Date", "Line", "Batch Code", "CRT #", "Initial Qty kg", "Fat %", "SNF %", "Acidity", "Temp °C", "Ageing hrs", "Status"]

    files_dir = [
        {
            "id": "batch_scores", "name": "batch_scores.csv", "tag": "Analysis Output",
            "total_rows": int(len(batches)), "shown_rows": int(len(batches)), "total_cols": int(len(batches.columns)),
            "desc": "All 201 graded multi-hour production batches (Table Butter & White Butter) ranked from #1 Golden to #201 Worst.",
            "cols": b_lbls,
            "rows": df_to_compact(batches, b_cols, {"golden_score": 2, "moisture_mean_pct": 3, "moisture_std_pct": 3, "bm_fat_pct": 3, "cream_flow_mean_kg_hr": 0, "churn_rpm_mean": 0, "salt_mean_pct": 3}),
        },
        {
            "id": "ml_benchmark", "name": "ml_benchmark.csv", "tag": "ML Results",
            "total_rows": int(len(bench)), "shown_rows": int(len(bench)), "total_cols": int(len(bench.columns)),
            "desc": "Complete 5-fold date-grouped CV & unseen future holdout comparison across all 4 algorithms and 4 plant targets.",
            "cols": m_lbls,
            "rows": df_to_compact(bench, m_cols, {"cv_r2": 3, "cv_rmse": 3, "cv_mae": 3, "oot_r2": 3, "oot_mae": 3}),
        },
        {
            "id": "golden_envelopes", "name": "golden_envelopes.csv", "tag": "Operator Guide",
            "total_rows": int(len(env)), "shown_rows": int(len(env)), "total_cols": int(len(env.columns)),
            "desc": "All 38 recommended Green Zone parameter ranges across TB/WB × Line 1/Line 2 with current plant compliance %.",
            "cols": e_lbls,
            "rows": df_to_compact(env, e_cols, {"plant_p5": 2, "plant_median": 2, "plant_p95": 2, "golden_low": 2, "golden_target": 2, "golden_high": 2, "compliance_pct": 1}),
        },
        {
            "id": "daily_plant_master", "name": "daily_plant_master.csv", "tag": "Processed Master",
            "total_rows": int(len(daily)), "shown_rows": int(len(daily)), "total_cols": int(len(daily.columns)),
            "desc": "All 122 calendar days (Aug – Nov 2026) joining daily butter output, buttermilk fat loss, line throughput, power & steam.",
            "cols": d_lbls,
            "rows": df_to_compact(daily, d_cols, {"cream_qty_kg": 0, "total_butter_kg": 0, "bm_fat_pct": 3, "bm_fat_kg": 0, "line_mt_per_hr_l1": 2, "line_mt_per_hr_l2": 2, "power_kwh_per_t_butter": 1, "steam_kg_per_t_butter": 1, "rolling7d_fat_loss_pct": 2}),
        },
        {
            "id": "data_hygiene_flags", "name": "data_hygiene_flags.csv", "tag": "Audit Log",
            "total_rows": int(len(hyg)), "shown_rows": int(len(hyg)), "total_cols": int(len(hyg.columns)),
            "desc": "Every suspicious cell, column shift, and tab-name typo quarantined for plant verification — nothing silently deleted.",
            "cols": hf_lbls,
            "rows": df_to_compact(hyg, hf_cols),
        },
        {
            "id": "cbmm_hourly_enriched", "name": "cbmm_hourly_enriched.csv", "tag": "Processed Master (Preview)",
            "total_rows": int(len(h)), "shown_rows": int(len(h_sub)), "total_cols": int(len(h.columns)),
            "desc": "Preview of 80 key hours (from #1 Golden TB, #1 Golden WB, 5 Sep >16% breach & worst TB) out of 2,695 total hourly rows.",
            "cols": h_lbls,
            "rows": df_to_compact(h_sub, h_cols, {"cream_flow_kg_hr": 0, "churn_rpm": 0, "work1_rpm": 0, "moisture_pct": 2, "salt_pct": 2, "scada_chilled_supply_c": 2}),
        },
        {
            "id": "crt_batches", "name": "crt_batches.csv", "tag": "Raw Extracted (Preview)",
            "total_rows": int(len(crt)), "shown_rows": int(len(crt_sub)), "total_cols": int(len(crt.columns)),
            "desc": "Preview of 50 Cream Ripening Tank (CRT) cream-ageing & fat/acidity records out of 350 extracted from daily sheet headers.",
            "cols": crt_lbls,
            "rows": df_to_compact(crt_sub, crt_cols, {"initial_qty_kg": 0, "crt_acidity": 3, "crt_ageing_hrs": 1}),
        },
    ]

    hyg_counts = hyg["flag_type"].value_counts().to_dict()
    hyg_examples = [
        [x["sheet_name"].strip(), x["line"], x["field"], str(x["raw_value"])[:40], x["flag_type"]]
        for _, x in hyg[hyg["flag_type"] != "FORMAT_TYPO"].head(14).iterrows()
    ]

    out = {
        "kpi": full["kpis"],
        "meta": full["meta"],
        "hist": hist,
        "monthly": monthly,
        "lines": lines,
        "lb": lb,
        "compare": compare,
        "impact": impact,
        "curves": curves,
        "env": env_out,
        "bench": bench_out,
        "algo_scatter": algo_scatter,
        "fi": fi,
        "hyg_counts": hyg_counts,
        "hyg_ex": hyg_examples,
        "events": int(len(pd.read_csv(os.path.join(D, "cbmm_events.csv")))),
        "crt": int(len(crt)),
        "files": files_dir,
    }
    s = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
    open(os.path.join(D, "dashboard_data.json"), "w").write(s)
    print(f"dashboard_data.json: {len(s)/1024:.1f} KB (includes {len(files_dir)} embedded datasets + 4-algo real scatter plots)")


if __name__ == "__main__":
    main()
