# Data & Domain Knowledge — Banas-III Butter Plant (Palanpur)

> **Purpose:** Complete domain and dataset reference for engineers and AI agents working on **Banas Dairy — Butter Plant 3 (Banas III), Palanpur, Gujarat**. Covers dairy process physics, acronym glossary, dataset lineage, the 4 data traps, all 6 batch-wise target distributions, Line 1 vs Line 2 benchmarks, and ROI arithmetic.

---

## 1. Banas-III Butter Plant Process Overview

Banas III (Palanpur, built with NDDB assistance) processes **17–18 LLPD** of milk and operates an **80 MTPD butter plant** running two continuous butter lines (**Line 1** and **Line 2**):

1. **Cream Separation & Buffer:** Milk separators extract ~38–40% fat cream into buffer tanks feeding two automated cream processing lines.
2. **Pasteurization & Standardization:** Cream passes through mass flow meters and plate heat exchangers; SCADA-controlled pneumatic valves regulate flow rate and fat percentage.
3. **Cream Ripening (CRT Vats):** Cream is held in **4 insulated double-jacketed ripening vats (`40 KL` each)** with scraper agitators below `8 °C` so milkfat crystallizes properly before churning.
4. **Continuous Butter Making (CBMM — Lines 1 & 2):**
   - **Churning Cylinder:** High-speed rotating beaters (`churn_rpm`) break the cream emulsion into butter grains and liquid **buttermilk (BM)**.
   - **Buttermilk Drainage & Chilled Circulation:** Chilled buttermilk (`bm_circ_temp_c`) and chilled wash water (`wash_water_temp_c`) cool and firm the grains while separating excess buttermilk.
   - **Working Section 1 & Vacuum Chamber:** Kneading augers (`work1_rpm`) expel trapped buttermilk and disperse water droplets uniformly; vacuum (`vacuum_bar`) removes entrapped air.
   - **Moisture / Brine Dosing (`Table Butter` only):** A variable-speed dosing pump (`moisture_pump_pct`) injects brine/water to hold salt near `2.58%` and moisture inside `15.81% – 15.92%` (below the `16.00%` FSSAI legal limit). **White Butter** is unsalted (`pump = 0%`).
   - **Discharge & Automated Packing:** Finished butter exits at `butter_temp_c` (`12.4 – 13.3 °C` ideal firm packing window) to trolley unloading and automated carton packing.

---

## 2. Acronym & Term Glossary

| Acronym | Full Meaning | Role in This Pipeline |
|---|---|---|
| **CBMM** | Continuous Butter Making Machine | Primary butter-making skid (Line 1 and Line 2). Source of 8 live `X` tags. |
| **CRT** | Cream Ripening Tank | Pre-shift 40 KL cream ageing tanks. Source of `crt_fat_pct` and `crt_ageing_hrs`. |
| **TB / WB** | Table Butter / White Butter | Salted (`~2.58%` salt, pump active) vs Unsalted (`0%` salt, pump `0%`). |
| **BM** | Buttermilk | Liquid byproduct after churning. Fat escaping into BM (`bm_fat_pct`) is direct yield loss. |
| **CIP** | Clean-in-Place | Automated caustic/acid sanitation cycle. Must be filtered out of live inference (`cream_flow < 500`). |
| **SCADA** | Supervisory Control & Data Acquisition | Plant control/historian layer providing utility tag `TT8317.101` (`scada_chilled_supply_c`). |
| **MIS** | Management Information System | Plant SQL/Oracle database storing daily production, fat loss, energy, and SCADA logs. |
| **LIMS** | Laboratory Information Management System | QA lab system for hourly moisture, salt, and color tests. **Not required live** at inference. |
| **FSSAI** | Food Safety & Standards Authority of India | Legal compliance ceiling: **butter moisture must not exceed `16.00%`**. |
| **MAE / RMSE / $R^2$** | Mean Absolute Error / Root Mean Squared Error / Coefficient of Determination | Regression evaluation metrics (MAE is in exact moisture `%` units). |
| **CV / OOF** | Cross-Validation / Out-of-Fold | Date-grouped 5-fold unseen-day evaluation preventing same-shift data leakage. |

---

## 3. Dataset Lineage & Processed Tables

Built from **43 raw plant workbooks/exports** covering **Aug 1 – Nov 21, 2026** (`122` calendar days in daily MIS; `113` active CBMM log days):

| File (`data/`) | Rows | Key Contents | Role |
|---|---|---|---|
| `cbmm_hourly_enriched.csv` | `2,695` (`2,652` clean, `43` quarantined) | Hourly CBMM parameters joined with `2,036` matched SCADA chilled-water hours and `350` CRT tank batches. `2,578` clean rows have valid `moisture_pct`. | Master ML training & replay dataset. |
| `batch_scores.csv` | `201` (`123` TB, `78` WB) | Every continuous batch ($\ge 5$ hrs) with `0–100` Golden Score, moisture mean/$\sigma$, `>16%` breach count, exit temp, BM fat %, and cream flow. | Golden vs Worst leaderboard & 6 bell curves. |
| `golden_envelopes.csv` | `38` | `plant_p5`, `plant_med`, `plant_p95`, `golden_low`, `golden_target`, `golden_high`, and `% in zone` across all 4 regimes (`TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`). | Operator Green Zones & Control Advisor reference targets. |
| `daily_plant_master.csv` | `122` | Daily butter production (MT), buttermilk fat loss (kg & %), power (`kWh/t`), steam (`kg/t`), chilled water, and CIP counts. | Executive KPIs & `₹0.96 Cr/yr` ROI calculation. |
| `dashboard_data.json` | — | Pre-aggregated KPIs, 6 batch-wise Gaussian bell curves, Top 5 / Worst 3 traces, Spearman correlation matrix, binned response curves, and 4-task ML benchmark. | Powers `dashboards/golden_batch_optimizer.html`. |

---

## 4. The 4 Real Data Traps (Quarantined, Never Silently Hidden)

`43` hourly rows were quarantined (`is_quarantined = True`) and preserved for plant reconciliation rather than blindly trained on:
1. **Decimal / Scale Entry Typos:** Manual log entries shifted by 10× (e.g., `158.0` instead of `15.80%` moisture, or misplaced decimals in vacuum/temperature).
2. **Meter & Mass-Balance Mismatches:** Discrepancies between flow-meter totals and booked fat recovery / tank levels.
3. **Idle / Startup / CIP Transients:** Hours with `cream_flow_kg_hr < 500 kg/hr` or `churn_rpm < 300 RPM` where the line was starting up, shutting down, or running CIP.
4. **Physical Out-of-Range Outliers:** Impossible sensor/manual values outside physical CBMM limits (e.g., negative vacuum or extreme temperature spikes).

*Note:* All 4 anomaly classes should be reconciled with plant QA/instrumentation engineers rather than assuming every anomaly is human typo vs. sensor drift.

---

## 5. All 6 Target Factors — Batch-Wise Distributions (`n = 201`)

All 6 charts in the dashboards share the **exact same Y-axis (`number of batches`)** with fitted Gaussian normal curves:

| # | Target Factor | Scope | Mean | $\sigma$ | `p10 – p90` | Target Zone | Physical & Financial Meaning |
|---|---|---|---|---|---|---|---|
| 1 | **Moisture %** | All 201 Batches | `15.776%` | `0.047%` | `15.711 – 15.828%` | **`15.81 – 15.92%`** (cap `16.0%`) | #1 financial lever. Too dry gives away butterfat; `>16.0%` violates FSSAI law. |
| 2 | **Salt %** | 123 TB Batches | `2.583%` | `0.013%` | `2.570 – 2.597%` | `2.56 – 2.60%` | Tightly controlled two-sided taste specification for Table Butter. |
| 3 | **Butter Color** | 122 TB Batches | `40.847` | `0.684` | `39.974 – 41.688` | `40.2 – 41.6` | Optical yellow color index ensuring uniform visual quality. |
| 4 | **Butter Exit Temp** | All 201 Batches | `13.358 °C` | `0.610 °C` | `12.65 – 14.14 °C` | `12.4 – 13.3 °C` | Right-skewed due to warm Line 2 runs (`>14 °C`), causing soft butter at packing. |
| 5 | **Buttermilk Fat Loss** | 200 Batches | `0.763%` | `0.097%` | `0.651 – 0.888%` | `0.50 – 0.70%` | Direct butterfat yield loss (`45.1 t` lost in 4 months). Lower is strictly better. |
| 6 | **Production Rate** | 184 Batches | `1.555 t/hr` | `0.439 t/hr` | `0.941 – 2.053 t/hr` | `1.65 – 2.20 t/hr` | Bimodal (Line 1 `~1.75 t/hr` vs Line 2 `~1.23 t/hr`). Higher steady rate lowers `kWh/t`. |

---

## 6. Line 1 vs. Line 2 Performance Audit & `₹0.96 Cr/yr` ROI Math

### Line 1 vs. Line 2 Summary

| Metric | Line 1 | Line 2 | Operational Takeaway |
|---|---|---|---|
| Clean logged production hours | `1,714` | `938` | Line 1 carries ~65% of plant runtime |
| Median cream flow (`kg/hr`) | **`4,934`** | `3,172` | Line 2 runs starved, raising agitation per kg (`RPM ÷ Flow`) |
| Median butter exit temp (`°C`) | **`12.98 °C`** | `13.60 °C` | Line 2 runs `+0.62 °C` warmer (softer butter) |
| Median production rate (`t/hr`) | **`1.75`** | `1.23` | Line 1 is 42% faster per operating hour |
| Mean moisture (`%`) | `15.789%` | `15.755%` | Line 2 runs drier (`-0.034%`), giving away more butterfat |
| Average Golden Score (`0–100`) | **`70.1`** | `62.7` | **Line 2 is the #1 operational uplift opportunity** |

### Conservative Annual Recovery Math (Butter Plant 3 Only)
- **4-Month Actual Butter Output:** `4,712.5 tonnes` → **Annualized:** `14,099 tonnes/year`.
- **1. Moisture Tightening (`15.777% → 15.836%`, the plant's own Golden Batch mean):** Recovers **`8.3 tonnes/year`** of butterfat.
- **2. Buttermilk Fat Loss Reduction (`0.751%` median → `0.695%` top-quartile target):** Recovers **`10.1 tonnes/year`** of butterfat (out of `45.1 t` lost in 4 months).
- **Total Recoverable Butterfat:** **`18.4 tonnes/year`** × **`₹520/kg`** = **`₹0.96 Cr/year`** (`₹8.0 Lakhs/month`).
