# Banas-III Butter Moisture Predictor & Golden Batch Optimization — Integration & Deployment Handoff

This repository contains the **100%-data production ML models**, **pure-NumPy training/retraining engine**, **audited historical baseline data**, and **UI/control reference** for **Banas Dairy — Butter Plant 3 (Palanpur, Gujarat)** (CBMM Lines 1 & 2, Table Butter & White Butter).

---

## 1. Repository Structure

```text
Banas Dairy Pipeline/
├── HANDOFF.md                             # This integration & deployment guide
├── requirements.txt                       # Minimal Python dependencies (numpy, pandas)
├── models/
│   └── moisture_predictor_100pct_data.json # Serialized 4 ML models + amplification + Green Zones
├── src/
│   ├── ml_models.py                       # Pure-NumPy implementations of RF, GBT, Ridge, CART
│   ├── build_moisture_predictor_100pct.py # Full 100%-data training, CV benchmark & JSON exporter
│   ├── run_golden_batch_analysis.py       # Batch scoring (0–100) & Golden Green Zone generator
│   └── build_dashboard_data.py            # Dashboard JSON & 6-factor bell curve builder
├── data/
│   ├── cbmm_hourly_enriched.csv           # Audited base dataset (2,695 rows; 2,652 clean)
│   ├── golden_envelopes.csv               # Golden Green Zone ranges (TB_L1, TB_L2, WB_L1, WB_L2)
│   ├── batch_scores.csv                   # 201 scored production batches (123 TB, 78 WB)
│   ├── daily_plant_master.csv             # 122-day plant summary (fat loss, power, steam, CIP)
│   └── dashboard_data.json                # Aggregated KPIs, 6 bell curves & driver correlations
└── reference_ui/
    ├── moisture_predictor_100pct.html     # Live Predictor, Control Advisor & 100%-data replays (UI ref)
    └── golden_batch_optimizer.html        # Golden Batch, Bell Curves & Green Zones (UI ref)
```

---

## 2. What Is Inside `models/moisture_predictor_100pct_data.json`

The JSON file is completely self-contained (zero `pickle` or `scikit-learn` version lock-in) and can be evaluated in **Python, Node.js, Go, Java, or C#** in `< 5 ms`.

Top-level keys:
- `meta`: Dataset span (`2026-08-01 to 2026-11-21`), `n_total = 2578` clean hourly rows, `trained_pct = 100` (zero duplicated or synthetic rows).
- `bench`: Full-data fit and 5-fold date-grouped CV metrics across all 4 algorithms.
- `replays`: 4 historical shift replays (`16 Nov #1 Golden`, `5 Sep 16.50% Breach`, `11 Nov 16.07% Breach`, `5 Nov Normal Shift`) evaluated on the 100%-trained models.
- `live_models`:
  - `features`: Exact ordered 15-element input vector expected by every model.
  - `rf`: Random Forest (`45` trees, `max_depth=9`, `min_samples_leaf=4`) + `medians` imputer.
  - `gbt`: Gradient Boosted Trees (`base`, `lr=0.075`, `75` trees, `max_depth=4`) + `medians` imputer.
  - `ridge`: Ridge Regression (`intercept`, `coef`, `means`, `stds`, `medians`).
  - `cart`: Decision Tree (`max_depth=7`, `min_samples_leaf=6`) + `medians` imputer.
  - `amp`: Per-model deviation amplification parameters (`alpha`, `mu_y`, `mu_pred`).
  - `regime_targets`: Golden Green Zone bounds (`low`, `target`, `high`, `p5`, `p95`) for `TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`.

---

## 3. Live 30-Minute Inference Pipeline Integration

In production, there are **no manual UI dials** — your ingestion pipeline feeds the **10 upstream `X` tags + 2 mode flags** every 30 minutes (aggregated over the preceding 5–30 minute window using median/mean to reject single-second sensor spikes).

### 3.1 Required Input Payload (10 Upstream `X` + 2 Context Flags)

| # | Field Key | Plant Source | Availability Tier | Sanity Bounds | Failsafe / Default |
|---|---|---|---|---|---|
| 1 | `inlet_temp_c` | CBMM PLC / HMI | Tier B · Live Machine | `5.0 – 15.0 °C` | Hold last good (max 5 min) |
| 2 | `cream_flow_kg_hr` | CBMM Mass Flow Meter | Tier B · Live Machine | `0 – 6,000 kg/hr` | **`< 500 kg/hr` = Line Idle / CIP (skip inference)** |
| 3 | `churn_rpm` | CBMM Cylinder VFD | Tier B · Live Machine | `0 – 1,800 RPM` | **`< 300 RPM` = Line Idle (skip inference)** |
| 4 | `work1_rpm` | CBMM Working-1 VFD | Tier B · Live Machine | `0 – 70 RPM` | Hold last good (max 2 min) |
| 5 | `vacuum_bar` | CBMM Vacuum Transmitter | Tier B · Live Machine | `0.00 – 1.20 bar` | Hold last good (max 5 min) |
| 6 | `bm_circ_temp_c` | CBMM BM Cooler RTD | Tier B · Live Machine | `0.5 – 10.0 °C` | Hold last good (max 5 min) |
| 7 | `wash_water_temp_c` | CBMM Wash Water RTD | Tier B · Live Machine | `0.5 – 10.0 °C` | Hold last good (max 5 min) |
| 8 | `pump_pct_clean` | CBMM Brine/Moisture VFD | Tier B · Live Machine | `0 – 100 %` | Force `0.0` when `is_tb == 0` (White Butter) |
| 9 | `scada_chilled_supply_c` | MIS SQL (`TT8317.101`) | Tier A · Confirmed SQL | `0.5 – 10.0 °C` | Fallback to `3.10 °C` (rolling median) |
| 10 | `crt_fat_pct` | CRT Tank Spec / Lab | Optional Pre-Shift | `32.0 – 45.0 %` | Fallback to `38.5 %` (zero pipeline stall) |
| — | `is_line1` | Endpoint / PLC Tag | Mode Flag | `1` (L1) or `0` (L2) | Derived from PLC source |
| — | `is_tb` | Recipe Tag / Pump > 2% | Mode Flag | `1` (TB) or `0` (WB) | Derived from active recipe |

> **Zero Data Leakage Rule:** Never pass finished-butter outputs (`butter_temp_c`, `salt_pct`, `color`) into `X`.  
> **Zero Live LIMS Dependency:** Live lab moisture is **not** required at inference time.

### 3.2 Exact 15-Feature Vector Construction (Must Match Training 1-for-1)

Compute these 3 derived physics ratios in your inference service before passing the 15-element array to any of the 4 models:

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
    int(inp["is_line1"]),
    is_tb,
    float(inp["inlet_temp_c"]),
    flow,
    rpm,
    w1,
    float(inp["vacuum_bar"]),
    float(inp["bm_circ_temp_c"]),
    float(inp["wash_water_temp_c"]),
    pump,
    float(inp["scada_chilled_supply_c"]),
    float(inp["crt_fat_pct"]),
    rpm_per_flow,
    work_agitation,
    effective_dosing,
]
```

### 3.3 Deviation Amplification ($\alpha$)

Tree ensembles average multiple trees, which shrinks extreme predictions toward the `15.78%` plant mean. Each model includes calibrated amplification parameters (`amp[model_key]`):

$$\hat{y}_{\text{amp}} = \mu_y + \alpha \cdot (\hat{y}_{\text{raw}} - \mu_{\text{pred}})$$

- Default calibrated values (`1.99×` RF, `2.22×` GBT, `2.25×` Ridge, `1.71×` CART) match historical dip/breach amplitudes (`±0.058%` RF full-data MAE).
- **Production Tuning Note:** Because amplification scales both signal and unseen-day sensor noise, consider exposing `alpha` as a backend config parameter (e.g., `1.3× – 1.5×` for conservative live alerting vs. full calibrated `alpha` for aggressive breach detection).

### 3.4 Two-Sided Target Band & Control Advisor Logic

- **Target Band:** **`15.81% – 15.92%`** (Sweet spot `15.86%`; hard FSSAI legal ceiling `16.00%`).
  - `< 15.81%`: **Too Dry (Fat Giveaway)** → Advisor searches upward adjustments.
  - `15.81% – 15.92%`: **On Target** → `Hold steady`.
  - `15.92% – 16.00%`: **High Buffer (Caution)** → Advisor trims dosing downward.
  - `> 16.00%`: **Legal Breach Risk** → Urgent downward adjustment.
- Reference implementation of the greedy coordinate search + coupled Golden anchor fallback is in `computeControlPlan()` inside `reference_ui/moisture_predictor_100pct.html`.

---

## 4. Flexible Retraining & Champion-Challenger Workflow

All 4 algorithms in `src/ml_models.py` are pure-NumPy and retrain from scratch on `2,500–10,000+` rows in **10–45 seconds**. There is no need for fragile online `partial_fit` updates.

### Recommended Retraining Policy When Lab Data Arrives

1. **Hourly / Per-Batch (When Lab Moisture Arrives):**
   - **Do NOT retrain on 1–5 new rows** (prevents overfitting to single lab-test noise).
   - Join the lab moisture value to the corresponding 30-min/hourly `X` record, log `|Actual_Lab - Predicted|` for live drift tracking, and append clean rows to `data/cbmm_hourly_enriched.csv` (or your SQL training view).
2. **When to Trigger Full 4-Algorithm Retraining (Configurable):**
   - **Scheduled:** **Weekly** or **Monthly** (recommended baseline for seasonal cream fat hardness shifts).
   - **Mini-Batch / Batch-Wise:** Automatically after every **`50 – 100`** newly verified lab-matched production hours.
   - **Drift-Triggered:** Automatically if rolling 48-hour live MAE exceeds **`±0.12%`**.
3. **Executing a Retrain:**
   ```bash
   pip install -r requirements.txt
   python3 src/build_moisture_predictor_100pct.py
   ```
   This retrains **all 4 algorithms** on 100% of clean rows, computes **5-fold date-grouped CV MAE** (to test generalization on unseen calendar days) + **100% fit & amplification (`alpha`)**, and writes an updated `models/moisture_predictor_100pct_data.json`.
4. **Champion-Challenger Gate Before Promotion:**
   - Compare each algorithm's `cv_mae` on the updated dataset.
   - Only promote the newly exported JSON to live inference if the winning model's `cv_mae` improves upon or stays within tolerance of the current production model and passes the sanity checks (`Dry < 15.81%`, `Golden ∈ [15.81%, 15.92%]`, `5 Sep Breach > 16.00%`).

---

## 5. Strictly Read-Only OT Safety Rules

- Never grant the edge/pipeline service `Write` access to any CBMM PLC, VFD, or SCADA setpoint.
- Keep `eth0` (OT/SCADA VLAN) and `eth1` (Plant IT/OG Dashboard VLAN) physically or VLAN-isolated with IP forwarding disabled.
- Filter out `cream_flow_kg_hr < 500` or active CIP rows before both live inference and retraining ingestion.
