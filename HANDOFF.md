# Banas-III Butter Moisture Predictor & Golden Batch Optimization — AI Agent & Engineering Handoff

> **Audience:** Downstream AI coding agents and backend/data engineers integrating this ML system into the existing **OG Plant Dashboard** and **30-minute live data pipeline** for **Banas Dairy — Butter Plant 3 (Palanpur, Gujarat)** (CBMM Lines 1 & 2, Table Butter & White Butter).
>
> **Full Knowledge Base:** For the complete reasoning behind every decision and full project context, read [`README.md`](README.md), [`docs/walkthrough.md`](docs/walkthrough.md), [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md), [`docs/DATA_AND_DOMAIN_KNOWLEDGE.md`](docs/DATA_AND_DOMAIN_KNOWLEDGE.md), [`docs/MODELING_AND_CONTROL_ARCHITECTURE.md`](docs/MODELING_AND_CONTROL_ARCHITECTURE.md), and [`docs/FACTORY_DEPLOYMENT_PLAN.md`](docs/FACTORY_DEPLOYMENT_PLAN.md).

---

## 1. Project Context & Core Design Decisions

1. **Two Connected Deliverables:**
   - **Real-Time Moisture Predictor & Two-Sided Control Advisor:** Predicts finished butter moisture % **without any live lab / LIMS input** using strictly **10 live upstream `X` parameters** (+ `is_line1`, `is_tb` mode flags), and recommends two-sided parameter adjustments around the **`15.81% – 15.92%`** Golden Target band (`15.86%` aim; `16.00%` hard FSSAI legal ceiling).
   - **Golden Batch Optimizer:** Grades production runs ($\ge 5$ hrs) on a `0–100` composite score, defines **Operator Green Zones** across all 4 regimes (`TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`), and quantifies **`₹0.96 Cr/yr`** (`18.4 t/yr` butterfat) recoverable value.
2. **Zero Data Leakage (`X` vs `Y`):**
   - Finished-butter outputs (`butter_temp_c`, `salt_pct`, `color`, `packing_temp`) happen *at or after* the churner exit and **must never** be passed into `X`.
3. **100% Real Clean Data (Zero Synthetic / Duplicate Rows):**
   - All 4 models in `models/moisture_predictor_100pct_data.json` are trained on **100% of clean plant rows** (`n = 2,578` hourly runs, `2026-08-01 to 2026-11-21`) with **zero `18×` or synthetic row duplication**.
4. **Why Variance Amplification (`alpha`) Exists:**
   - Tree ensembles (`RF`, `GBT`) average many trees, which shrinks extreme predictions toward the `15.78%` plant mean. Applying $\hat{y}_{\text{amp}} = \mu_y + \alpha \cdot (\hat{y}_{\text{raw}} - \mu_{\text{pred}})$ restores realistic dip/breach amplitudes (`±0.0581%` RF full-data MAE, `52.2%` $R^2$; strict unseen-day 5-fold CV MAE remains `~±0.088%`).
   - **Production Note:** `alpha` is a post-prediction scalar stored in `live_models.amp` — it can be tuned (e.g., `1.3× – 1.5×` for conservative live alerting vs. full calibrated `1.99×`) without retraining the trees.

---

## 2. Repository Structure & File Roles

```text
Banas Dairy Pipeline/
├── HANDOFF.md                              # This AI-agent & engineering integration guide
├── requirements.txt                        # numpy>=1.24.0, pandas>=2.0.0 (zero sklearn/pickle)
├── models/
│   └── moisture_predictor_100pct_data.json # THE TRAINED MODEL: 4 serialized models + amp + Green Zones
├── src/
│   ├── ml_models.py                        # Pure-NumPy implementations of RF, GBT, Ridge, CART
│   ├── build_moisture_predictor_100pct.py  # 100%-data trainer, 5-fold CV benchmark & JSON exporter
│   ├── run_golden_batch_analysis.py        # Batch scoring (0–100) & Golden Green Zone generator
│   └── build_dashboard_data.py             # Golden Batch dashboard JSON & 6-factor bell curve builder
├── data/
│   ├── cbmm_hourly_enriched.csv            # Audited base dataset (2,695 rows; 2,652 clean; 43 quarantined)
│   ├── golden_envelopes.csv                # Golden Green Zone ranges (TB_L1, TB_L2, WB_L1, WB_L2)
│   ├── batch_scores.csv                    # 201 scored production batches (123 TB, 78 WB)
│   ├── daily_plant_master.csv              # 122-day plant summary (fat loss, power, steam, CIP)
│   └── dashboard_data.json                 # Aggregated KPIs, 6 bell curves & driver correlations
└── dashboards/
    ├── moisture_predictor_100pct.html      # Reference JS: predictWith(), computeControlPlan() & 4 replays
    └── golden_batch_optimizer.html         # Reference JS: 6 bell curves, Green Zones & batch drilldown
```

### How to Use Each File
- **`models/moisture_predictor_100pct_data.json` (The Trained Brain):** Load once at backend startup. Contains `live_models.rf`, `live_models.gbt`, `live_models.ridge`, `live_models.cart`, `live_models.amp`, `live_models.features`, and `live_models.regime_targets`. Can be evaluated in **Python, Node.js, Go, Java, or C#** in `< 5 ms`.
- **`src/ml_models.py` + `src/build_moisture_predictor_100pct.py` (The Training Factory):** Run `python3 src/build_moisture_predictor_100pct.py` whenever retraining. It reads `data/cbmm_hourly_enriched.csv` and overwrites `models/moisture_predictor_100pct_data.json` using repo-relative paths.
- **`src/run_golden_batch_analysis.py` + `src/build_dashboard_data.py` (Batch & KPI Analytics):** Optional scripts if the OG dashboard also wants to recompute `batch_scores.csv`, `golden_envelopes.csv`, and `dashboard_data.json` as new months arrive. *(Note: check/update path constants at the top of those two scripts if running them inside this repo.)*
- **`dashboards/*.html` (Logic & UI Blueprint Only):** Do **not** deploy these HTML files directly. Extract `buildFeatureVec()`, `predictRawWith()`, `predictWith()`, and `computeControlPlan()` from `dashboards/moisture_predictor_100pct.html` into your backend/frontend.

---

## 3. Live 30-Minute Inference Pipeline Contract

In production, there are **no manual UI dials**. Every 30 minutes, your ingestion pipeline aggregates the preceding 5–30 minute window of PLC/SCADA tags (median/mean to filter single-second spikes) and calls the inference service.

### 3.1 Input Payload (10 Upstream `X` + 2 Mode Flags)

| # | Field Key | Plant Source | Tier | Sanity Bounds | Failsafe / Idle Rule |
|---|---|---|---|---|---|
| 1 | `inlet_temp_c` | CBMM PLC / HMI | Tier B | `5.0 – 15.0 °C` | Hold last good (max 5 min) |
| 2 | `cream_flow_kg_hr` | CBMM Mass Flow Meter | Tier B | `0 – 6,000 kg/hr` | **`< 500 kg/hr` = Line Idle / CIP (skip inference)** |
| 3 | `churn_rpm` | CBMM Cylinder VFD | Tier B | `0 – 1,800 RPM` | **`< 300 RPM` = Line Idle (skip inference)** |
| 4 | `work1_rpm` | CBMM Working-1 VFD | Tier B | `0 – 70 RPM` | Hold last good (max 2 min) |
| 5 | `vacuum_bar` | CBMM Vacuum Transmitter | Tier B | `0.00 – 1.20 bar` | Hold last good (max 5 min) |
| 6 | `bm_circ_temp_c` | CBMM BM Cooler RTD | Tier B | `0.5 – 10.0 °C` | Hold last good (max 5 min) |
| 7 | `wash_water_temp_c` | CBMM Wash Water RTD | Tier B | `0.5 – 10.0 °C` | Hold last good (max 5 min) |
| 8 | `pump_pct_clean` | CBMM Brine/Moisture VFD | Tier B | `0 – 100 %` | **Force `0.0` when `is_tb == 0` (White Butter)** |
| 9 | `scada_chilled_supply_c` | MIS SQL (`TT8317.101`) | Tier A | `0.5 – 10.0 °C` | Fallback to `3.10 °C` |
| 10 | `crt_fat_pct` | CRT Tank Spec / Lab | Optional | `32.0 – 45.0 %` | Fallback to `38.5 %` (never stall pipeline) |
| — | `is_line1` | PLC Endpoint | Mode | `1` (L1) / `0` (L2) | Derived from PLC source |
| — | `is_tb` | Recipe / Pump > 2% | Mode | `1` (TB) / `0` (WB) | Derived from active recipe |

### 3.2 Exact 15-Feature Vector Construction (Must Match Training 1-for-1)

```python
flow = max(500.0, float(inp["cream_flow_kg_hr"]))
rpm = float(inp["churn_rpm"])
w1 = float(inp["work1_rpm"])
is_tb = int(inp["is_tb"])
pump = float(inp["pump_pct_clean"]) if is_tb == 1 else 0.0

rpm_per_flow = rpm / flow
work_agitation = (w1 * rpm) / 50000.0
effective_dosing = pump * (w1 / 41.0) if is_tb == 1 else (w1 - 43.0) * 1.5

x_vec = [
    int(inp["is_line1"]), is_tb, float(inp["inlet_temp_c"]), flow, rpm, w1,
    float(inp["vacuum_bar"]), float(inp["bm_circ_temp_c"]), float(inp["wash_water_temp_c"]),
    pump, float(inp["scada_chilled_supply_c"]), float(inp["crt_fat_pct"]),
    rpm_per_flow, work_agitation, effective_dosing,
]
```

### 3.3 Inference + Amplification (`predictWith()` Logic)

- **Tree traversal (`rf`, `gbt`, `cart`):** Replace any `NaN` with `model["medians"][i]`. Walk `node = node["l"] if x[node["f"]] <= node["t"] else node["r"]` until `"v"` is present.
  - `rf`: average of all 45 trees.
  - `gbt`: `base + lr * sum(tree_outputs)`.
  - `cart`: single tree output.
- **Linear (`ridge`):** `intercept + sum(coef[i] * ((x[i] - means[i]) / (stds[i] or 1)))`.
- **Amplification:** `y_amp = amp["mu_y"] + alpha * (y_raw - amp["mu_pred"])` (where `alpha` defaults to `amp["alpha"]`, or a backend-configured override).

### 3.4 Expected Output Payload to OG Dashboard

```json
{
  "line": "L1",
  "product": "TB",
  "model": "rf",
  "predicted_moisture": 15.74,
  "status": "BELOW_TARGET",
  "target_band": [15.81, 15.92],
  "legal_limit": 16.00,
  "recommended_adjustments": [
    { "key": "pump_pct_clean", "action": "Increase", "from": 22.4, "to": 35.0, "unit": "%" },
    { "key": "work1_rpm", "action": "Increase", "from": 36, "to": 40, "unit": "RPM" }
  ]
}
```
- **Status thresholds:** `< 15.81` = `BELOW_TARGET` (lift); `15.81 – 15.92` = `ON_TARGET` (hold steady); `15.92 – 16.00` = `HIGH_BUFFER` (trim down); `> 16.00` = `BREACH_RISK` (urgent reduce).
- Port `computeControlPlan()` from `dashboards/moisture_predictor_100pct.html` for the exact greedy multi-step coordinate search + coupled Golden anchor fallback.

---

## 4. Flexible Retraining & Champion-Challenger Workflow

All 4 algorithms in `src/ml_models.py` are pure-NumPy and retrain from scratch on `2,500–10,000+` rows in **10–45 seconds** (no fragile `partial_fit` needed).

1. **Hourly / Per-Lab-Result (Log & Score Only — Do NOT Retrain on 1 Row):**
   - Join each new lab `moisture_pct` to its matching 30-min/hourly `X` snapshot, log `|Actual - Predicted|` for drift monitoring, and append clean rows (`is_quarantined = False`) to `data/cbmm_hourly_enriched.csv`.
2. **Retraining Triggers (Configurable):**
   - **Scheduled:** **Weekly** or **Monthly** (handles seasonal milkfat hardness shifts).
   - **Mini-Batch / Batch-Wise:** Every **`50 – 100`** newly verified lab-matched rows.
   - **Drift-Triggered:** Whenever rolling 48-hour live MAE exceeds **`±0.12%`**.
3. **How to Retrain & Adjust Amplification (`alpha`):**
   - Optional: adjust `alpha` logic in `src/build_moisture_predictor_100pct.py` (lines 130–132).
   - Run:
     ```bash
     pip install -r requirements.txt
     python3 src/build_moisture_predictor_100pct.py
     ```
   - This retrains all 4 models on 100% of clean rows, computes **5-fold date-grouped CV MAE** + **100% fit**, and overwrites `models/moisture_predictor_100pct_data.json`.
4. **Champion-Challenger Gate:**
   - Compare `cv_mae` across all 4 models in `bench`. Promote the new `models/moisture_predictor_100pct_data.json` only if the winning model passes sanity checks (`Dry < 15.81%`, `Golden ∈ [15.81%, 15.92%]`, `5 Sep Breach > 16.00%`) and beats/matches the outgoing `cv_mae`.

---

## 5. Strictly Read-Only OT Safety Rules

- Never grant the edge/pipeline service `Write` access to any CBMM PLC, VFD, or SCADA setpoint.
- Keep `eth0` (OT/SCADA VLAN) and `eth1` (Plant IT/OG Dashboard VLAN) physically or VLAN-isolated with IP forwarding disabled.
- Filter out `cream_flow_kg_hr < 500` or active CIP rows before both live inference and retraining ingestion.
