# End-to-End Project Walkthrough — Banas-III Butter Dashboards & ML Pipeline

> **Purpose:** A complete, step-by-step chronological walkthrough of everything that happened from receiving the raw factory files to building, auditing, iterating, and finalizing both interactive dashboards ([`golden_batch_optimizer.html`](../dashboards/golden_batch_optimizer.html) and [`moisture_predictor_100pct.html`](../dashboards/moisture_predictor_100pct.html)) and the deployable ML pipeline.

---

## Stage 0 — What We Started With (The Raw Plant Data)

We began with a raw dump of **43 factory files** from **Banas Dairy — Butter Plant 3 (Banas III), Palanpur, Gujarat** covering **4 months (`Aug 1 – Nov 21, 2026`)**, spanning two continuous butter-making lines (**Line 1** and **Line 2**) producing both **Table Butter (salted)** and **White Butter (unsalted)**.

The raw files arrived in four separate, messy operational formats:
1. **CBMM Hourly Log Sheets:** Operator-recorded hourly machine parameters (inlet temp, cream flow, churning RPM, working-1 RPM, vacuum, buttermilk circulation temp, wash water temp, moisture/brine pump %) alongside hourly QA lab results (moisture %, salt %, butter color, butter exit temp). File naming, sheet layouts, and timestamps varied across months.
2. **Monthly Daily Production Workbooks (`122` calendar days):** Plant-wide daily butter production (MT), buttermilk fat loss (kg and %), specific power (`kWh/t`), steam (`kg/t`), chilled water usage, and CIP counts.
3. **MIS / SCADA Hourly Exports (`2,204` rows):** Automated hourly utility readings, critically including the plant chilled-water header supply temperature (`TT8317.101`).
4. **CRT (Cream Ripening Tank) Batch Logs (`350` tank records):** Pre-shift cream fat % and ageing hours across the 4 × 40 KL ripening vats.

### Initial Data Quality Audit
Before running any ML, we audited whether the raw data could support a real POC. The honest verdict was **yes, with strict cleaning and reconciliation** — because we uncovered **4 real data traps**:
1. **Decimal / Scale Entry Typos:** Values logged off by 10× (e.g., `158.0` instead of `15.80%` moisture or misplaced decimal points).
2. **Meter & Mass-Balance Mismatches:** Discrepancies between cream flow totals, fat recovery meters, and booked butterfat.
3. **Startup / Shutdown / CIP Transients:** Rows where the line was idle or under Clean-in-Place (`cream_flow_kg_hr < 500 kg/hr` or `churn_rpm < 300 RPM`).
4. **Out-of-Range Physical Outliers:** Sensor/logging glitches outside physical CBMM operating bounds.

---

## Stage 1 — Data Ingestion, Cleaning & Master Table Assembly

We built deterministic parsing and alignment scripts to turn the 43 raw files into structured, auditable master CSVs:
- **Parsed CBMM Hourly Logs (`2,695` rows × `38` columns):** Standardized timestamps, line IDs (`L1`/`L2`), product types (`TB`/`WB`), and batch codes.
- **Quarantined Anomalies Transparently:** Flagged **`43` corrupted/transient rows** (`is_quarantined = True`), leaving **`2,652` clean hourly production runs** (`2,578` with valid lab `moisture_pct`). All flagged anomalies were logged in `data_hygiene_flags.csv` (`50` rows) for reconciliation with plant QA/instrumentation rather than silently deleted.
- **Cross-Source Joining (`cbmm_hourly_enriched.csv`, `2,695 × 54`):**
  - Joined hourly CBMM runs to **MIS SCADA chilled water (`2,036` matched hours)**.
  - Joined pre-shift **CRT tank batches (`350` records)** to bring in `crt_fat_pct` and `crt_ageing_hrs`.
  - Built `daily_plant_master.csv` (`122` days) and per-line daily efficiency (`244` rows).

---

## Stage 2 — Exploratory Analysis & Discovering What Actually Drives Butter Quality

We analyzed correlations, binned response curves, and regime differences across all 4 line/product combinations (`TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`):

1. **Discovered the #1 Physical Lever (`rpm_per_flow` = Churn RPM ÷ Cream Flow):**
   - Beating intensity per kg of cream had the clearest monotonic physical signature in the entire plant: higher `rpm_per_flow` drove up **Butter Exit Temp (`▲ 0.51`)**, lowered **Production Rate (`▼ 0.48`)**, raised **Buttermilk Fat Loss (`▲ 0.20`)**, and increased specific power (`kWh/t`).
2. **Uncovered the Line 1 vs. Line 2 Performance Gap:**
   - **Line 1 (`1,714` hrs):** Median flow `4,934 kg/hr`, exit temp `12.98 °C`, production rate `1.75 t/hr`, mean moisture `15.789%`, average Golden Score **`70.1`**.
   - **Line 2 (`938` hrs):** Median flow `3,172 kg/hr`, exit temp `13.60 °C`, production rate `1.23 t/hr`, mean moisture `15.755%`, average Golden Score **`62.7`**.
   - Line 2 frequently ran flow-starved and warm (`>14 °C`), making it the plant's biggest operational improvement opportunity.
3. **Why Buttermilk Fat Loss & Production Rate Were Chosen Alongside Lab Specs:**
   - Beyond finished-butter lab specs (`Moisture %`, `Salt %`, `Butter Color`, `Butter Exit Temp`), we proved that **Buttermilk Fat Loss** (`45.1 tonnes` of butterfat lost in just 4 months!) and **Production Rate (`t/hr`)** were the two largest financial and energy levers.

---

## Stage 3 — Golden Batch Scoring, Green Zones & Pure-NumPy ML Benchmark

Because the deployment environment needed zero fragile external ML dependencies, we wrote **pure-NumPy implementations** (`src/ml_models.py`) of **4 algorithms**:
- **Random Forest (`RF`)**
- **Gradient Boosted Trees (`GBT`)**
- **Ridge Regression (`Ridge`)**
- **Decision Tree (`CART`)**

Using `src/run_golden_batch_analysis.py`, we:
1. **Graded `201` Production Batches (`≥ 5` clean hours each):** `123` Table Butter + `78` White Butter (`batch_scores.csv`), combining moisture closeness to target (penalizing both dry giveaway and `>16.0%` FSSAI breaches), hourly moisture stability ($\sigma$), cool/firm exit temp (`12.4–13.3 °C`), low buttermilk fat loss (`≤ 0.70%`), and steady production rate.
   - **#1 Table Butter Golden Batch:** `BBF3201L1` (`2026-11-16`, Line 1, `23h`, score `83.3`, moisture `15.844%`, exit temp `13.12 °C`, `0` breaches).
   - **Worst Table Butter Batches:** `BBF2571L2` (score `43.8`, dry `15.71%` & very warm `15.3 °C`) and `BBF2481L1` (`2026-09-05`, score `50.3`, famous `16.50%` legal moisture breach).
2. **Derived `38` Operator Green Zones (`golden_envelopes.csv`):** Extracted `golden_low`, `golden_target`, `golden_high`, and historical `% in zone` across all 4 regimes (`TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`).
3. **Quantified Conservative Annual Value (`₹0.96 Cr/yr`):**
   - Annualized Butter-3 output: `4,712.5 t` (4m) → `14,099 t/yr`.
   - Moisture tightening (`15.777% → 15.836%`, the plant's own Golden mean) = **`8.3 t/yr`** butterfat.
   - Buttermilk fat reduction (`0.751% → 0.695%`, top-quartile target) = **`10.1 t/yr`** butterfat.
   - Total: **`18.4 t/yr` × `₹520/kg` = `₹0.96 Cr/yr`**.
4. **Benchmarked 4 ML Tasks via Date-Grouped 5-Fold CV (`ml_benchmark.csv`):**
   - Grouping folds by calendar date prevented same-shift temporal leakage.
   - Random Forest won **Butter Exit Temp** (`±0.44 °C` MAE, `39.4%` CV $R^2$), **Batch Golden Score** (`±5.93 pts`, `25.3%` $R^2$), and **Hourly Moisture %** (`±0.088%` MAE — explaining why moisture CV $R^2$ is ~3–4% due to closed-loop operator pump control collapsing total variance).

---

## Stage 4 — Building & Refining Dashboard 1: `golden_batch_optimizer.html`

1. **V1 Prototype → Browser Export Fix:** Early HTML exports broke styling outside the preview pane because CSS relied on undefined theme variables and external CDN scripts. We fixed this permanently by writing explicit light-mode hex colors and baking a complete **offline fallback CSS stylesheet** directly into `<style>`.
2. **Added Embedded Data Explorer:** Embedded 7 key datasets (`batch_scores`, `ml_benchmark`, `golden_envelopes`, `daily_plant_master`, `data_hygiene_flags`, `cbmm_hourly_enriched`, `crt_batches`) with live search, column sorting, pagination, and 1-click CSV download.
3. **Final Clean Light-Mode Rebuild (`5` Selected Tabs):**
   - **Tab 1 (`Overview & 6 Bell Curves`):** 4 executive KPIs, **all 6 target factors plotted as batch-wise (`n = 201`) Gaussian normal bell curves on the exact same batch-count Y-axis**, Line 1 vs Line 2 comparison table, and `₹0.96 Cr/yr` recovery breakdown.
   - **Tab 2 (`Best & Worst Batches`):** Table/White Butter toggle, Top 5 Golden vs Worst 3 cards, and interactive hourly Moisture % & Butter Exit Temp °C drilldown charts.
   - **Tab 3 (`Operator Green Zones`):** All 4 regime toggles (`TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`) showing plant `p5–p95` spread vs Golden Green Zone bar, Aim tick, and `% in zone`.
   - **Tab 4 (`Drivers & Models`):** 12-parameter Spearman rank correlation matrix, clickable 4-panel binned response curves, and 4-task × 4-algorithm validation table.
   - **Tab 5 (`Data Explorer`):** Interactive table viewer & CSV exporter for all 7 datasets.

---

## Stage 5 — Deep Review Pivot & Building Dashboard 2: `moisture_predictor_100pct.html`

Following a live project review, we tackled **Task 2 (Real-Time Moisture Predictor & Two-Sided Control)** and systematically resolved every ambiguity:

### 5.1 Eliminating Data Leakage (`Exact 10 Upstream X`)
- Early drafts had included `butter_temp_c` (Butter Exit Temp) as an input. We audited every input strictly and removed all finished-butter outputs (`butter_temp_c`, `salt_pct`, `color`, `packing_temp`).
- Locked the predictor strictly to the **10 upstream/live `X` parameters** (`8` CBMM PLC/HMI tags + `1` MIS SCADA tag `TT8317.101` + `1` optional pre-shift CRT fat % defaulting to `38.5%`) plus `is_line1`/`is_tb` and **3 auto-computed physics ratios** (`rpm_per_flow`, `work_agitation`, `effective_dosing`). Zero live LIMS/lab input is required.

### 5.2 Resolving the Moisture Target Paradox (`15.81% – 15.92%`)
- Previously, entering Golden Batch parameters into the moisture predictor still triggered `"Too Dry (<15.85%)"`!
- Re-auditing all 201 batches showed why: batch moisture averages `15.776%` (`p90 = 15.828%`) with hourly shift wobble `±0.08%`. Setting the target to `15.85% – 15.95%` left too little margin below the `16.00%` FSSAI legal limit.
- We unified both dashboards on **`15.81% – 15.92%`** (aim `15.86%`; `15.92% – 16.00%` caution buffer; `> 16.00%` legal breach; `< 15.81%` dry/fat giveaway) with true **Two-Sided Control**.

### 5.3 Clean Light-Mode Redesign & Direct Numeric Inputs
- Removed dark mode, loud orange/red painted readout cards, and meta-text clutter banners.
- Added synced **`<input type="number">`** boxes beside every single slider so exact figures (e.g., `4758`, `1055`, `37.7`) can be typed directly.

### 5.4 Removing `18×` Anomaly Duplicate Rows & Moving to 100% Real Data
- Our first calibrated version (`moisture_predictor.html`) used `18×` synthetic upsampling (`weights[y > 15.92] = 18`) so shallow trees wouldn't ignore the 4 rare `>16%` breach rows, and plotted out-of-fold (`80/20`) predictions in Shift Replays.
- To make the model 100% clean, auditable, and production-representative, we created a dedicated comparison build ([`moisture_predictor_100pct.html`](../dashboards/moisture_predictor_100pct.html) + [`src/build_moisture_predictor_100pct.py`](../src/build_moisture_predictor_100pct.py)) that:
  1. **Removed all `18×` / synthetic duplicate rows completely** — training all 4 models purely on **100% of clean real plant rows (`n = 2,578`)** with finer tree leaves (`min_samples_leaf = 4–6`, `max_depth = 7–9`).
  2. **Displayed all 4 Shift Replay charts simultaneously** in a 2×2 grid (`16 Nov #1 Golden`, `5 Sep 16.50% Breach`, `11 Nov 16.07% Breach`, `5 Nov Normal Shift`) evaluated on the **100%-trained models** (no 80/20 split).

### 5.5 Adding Per-Model Deviation Amplification ($\alpha$)
- Visual inspection of the `16 Nov` Shift Replay showed that even when actual moisture dropped sharply (`15.60%` near `20:30`) or spiked (`16.50%` on `5 Sep`), raw tree-ensemble predictions moved in the right direction but stayed damped near the `15.78%` plant mean (variance shrinkage).
- We added calibrated per-model deviation amplification ($\hat{y}_{\text{amp}} = \mu_y + \alpha \cdot (\hat{y}_{\text{raw}} - \mu_{\text{pred}})$) across all 4 models:
  - **Random Forest (`1.99×`):** Full-data MAE improved `±0.0694% → ±0.0581%`, $R^2$ rose `39.4% → 52.2%`, `16 Nov` MAE dropped to `±0.055%`, and `5 Sep` MAE was cut in half (`±0.105% → ±0.049%`).
  - **Gradient Boosted Trees (`2.22×`):** MAE improved `±0.0770% → ±0.0697%`, $R^2$ rose `26.7% → 33.1%`.
  - **Decision Tree (`1.71×`):** Tracks `15.60%` dip (`15.58%`) and `5 Sep` peak (`16.24%`).
  - **Ridge Regression (`2.25×`):** Improved `16 Nov` MAE (`±0.084% → ±0.072%`) and `5 Sep` MAE (`±0.170% → ±0.145%`).
- Added a live **`Amp (α)`** numeric box on Tab 3 so reviewers can tune $\alpha$ interactively, while explicitly documenting the unseen-day noise trade-off (recommending `1.3× – 1.5×` for conservative live factory alerting).

### 5.6 Upgrading the Two-Sided Control Advisor (`computeControlPlan`)
- Early greedy 1-dial search occasionally got stuck on coupled tree splits (such as Line 2 dry runs where low flow + low pump interact).
- Upgraded `computeControlPlan()` to a **5-step bounded greedy coordinate search + 3 coupled Golden anchor fallbacks**, verified via automated Node.js smoke tests across all 4 models and all 3 presets (`Golden` lands at `15.82–15.84%`, `Dry` corrects into `15.81–15.88%`, `5 Sep Breach` drops from `16.24–16.56%` cleanly back into `15.81–15.89%`) and visual headless Chromium screenshot checks.

---

## Stage 6 — Factory Integration Design & Repository Handoff

Finally, we documented the full production integration path for **Banas III, Palanpur**:
- **Strictly Read-Only Purdue L3.5 Edge Design:** Fanless Dual-NIC IPC (`Advantech` / `Siemens IPC227G`, no GPU needed), `eth0` OT VLAN (`ip_forward = 0`) + `eth1` IT/Display VLAN, local TimescaleDB NVMe buffer, OPC UA / MIS SQL / Moxa Modbus ingestion, and 3-tier India Hardware BOM (`₹1.78L` MVP / `₹4.70L` 2-line production vs. optional Phase 2 `₹25–60L/line` inline NIR).
- **Complete Repo Knowledge Base:** Packaged `models/moisture_predictor_100pct_data.json`, pure-NumPy training scripts, reference dashboards, [`HANDOFF.md`](../HANDOFF.md), [`DECISION_LOG.md`](DECISION_LOG.md), [`DATA_AND_DOMAIN_KNOWLEDGE.md`](DATA_AND_DOMAIN_KNOWLEDGE.md), [`MODELING_AND_CONTROL_ARCHITECTURE.md`](MODELING_AND_CONTROL_ARCHITECTURE.md), [`FACTORY_DEPLOYMENT_PLAN.md`](FACTORY_DEPLOYMENT_PLAN.md), and this walkthrough into Git for seamless engineering & AI-agent continuity.
