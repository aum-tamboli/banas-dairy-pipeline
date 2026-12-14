# Complete Engineering Decision Log — Banas-III Butter Pipeline

> **Purpose:** This document records **every significant decision** made while building the Banas-III Butter Moisture Predictor and Golden Batch Optimizer — including what alternatives existed, **the specific reasoning ("WHY") behind each choice**, and the practical consequences/trade-offs.

---

## Table of Contents
1. [Data Scope, Regime Segmentation & Hygiene Decisions (D1–D4)](#1-data-scope-regime-segmentation--hygiene-decisions)
2. [Feature Selection & Target Band Decisions (D5–D9)](#2-feature-selection--target-band-decisions)
3. [Machine Learning, Training & Amplification Decisions (D10–D15)](#3-machine-learning-training--amplification-decisions)
4. [Two-Sided Control Advisor & Golden Batch Decisions (D16–D18)](#4-two-sided-control-advisor--golden-batch-decisions)
5. [Dashboard UX & Factory OT/IT Deployment Decisions (D19–D21)](#5-dashboard-ux--factory-otit-deployment-decisions)

---

## 1. Data Scope, Regime Segmentation & Hygiene Decisions

### D1. Segmenting the Plant into 4 Operating Regimes (`TB_L1`, `TB_L2`, `WB_L1`, `WB_L2`)
- **Decision:** Separate all Golden Green Zones, batch leaderboards, and model mode flags by **Product Type (`Table Butter` vs `White Butter`)** and **Machine Line (`Line 1` vs `Line 2`)**.
- **Alternatives Considered:** One single plant-wide operating range across all runs.
- **Why We Did This:**
  1. **Physical recipe difference:** Table Butter (TB) is salted (`~2.58%` salt) and actively uses the **Moisture / Brine Dosing Pump (`~22–40%`)**, whereas White Butter (WB) is unsalted (`pump = 0%`). Pooling them corrupts pump targets and moisture-dosing correlations.
  2. **Machine capacity difference:** Line 1 and Line 2 are physically distinct CBMM machines operating at very different throughputs (`Line 1` median `4,934 kg/hr`, `1.75 t/hr`, exit temp `12.98 °C` vs `Line 2` median `3,172 kg/hr`, `1.23 t/hr`, exit temp `13.60 °C`). Telling a Line 2 operator to run Line 1's `4,810 kg/hr` flow setpoint is physically invalid.
- **Consequence:** Every operator Green Zone and live model prediction is conditioned on `is_line1` and `is_tb`, eliminating cross-line/cross-product bias.

### D2. Quarantining 43 Anomalous Hourly Rows Instead of Silently Deleting or Training on Them
- **Decision:** Flag `43` of `2,695` hourly CBMM rows with `is_quarantined = True` (leaving `2,652` clean hourly runs, `2,578` with valid moisture), and preserve every flagged anomaly transparently in `data_hygiene_flags.csv`.
- **Alternatives Considered:** (a) Train on raw uncleaned data; (b) permanently delete outliers without logging them.
- **Why We Did This:** Raw factory Excel sheets contain **4 real data traps**: decimal/scale typos (e.g., `158.0` instead of `15.80` or `0.15`), meter/entry mismatches, idle/CIP startup transitions (`cream_flow_kg_hr < 500`), and extreme impossible readings. Training on them corrupts regression slopes and tree splits; silently deleting them hides real plant data-logging issues that must be reconciled with plant QA/instrumentation engineers.
- **Consequence:** Clean model training (`2,578` valid moisture hours) with 100% auditability for plant stakeholders.

### D3. Minimum 5-Hour Threshold for Batch Scoring (`n = 201` Batches)
- **Decision:** Score only continuous production batches with `≥ 5` clean logged hours (`123` Table Butter + `78` White Butter = `201` batches).
- **Alternatives Considered:** Include 1–4 hour short trials or partial changeover runs.
- **Why We Did This:** Short 1–3 hour runs are dominated by startup/shutdown transients, unstable temperatures, and meaningless standard deviations ($\sigma$ of moisture over 2 points is statistically noise). Requiring `≥ 5` hours ensures every Golden Score and bell curve reflects steady-state commercial production.
- **Consequence:** Clean, unimodal batch-wise distributions across all 6 target factors.

### D4. Aligning Hourly CBMM Logs with SCADA (`TT8317.101`) & Pre-Shift CRT Tank Batches
- **Decision:** Join `cbmm_hourly.csv` to hourly MIS SCADA chilled-water supply (`2,036` matched hours) and pre-shift Cream Ripening Tank (`crt_batches.csv`, `350` tank records) fat % and ageing hours.
- **Alternatives Considered:** Use CBMM log sheets in isolation.
- **Why We Did This:** Butter moisture and exit temperature depend heavily on **upstream cooling capacity** (chilled-water header temperature `TT8317.101`) and **incoming cream richness** (`crt_fat_pct`), neither of which is controlled inside the CBMM skid alone.
- **Consequence:** Captures upstream utility/raw-material drift while keeping missing-value fallbacks (`3.10 °C` chilled water, `38.5%` CRT fat) so the live pipeline never stalls if a tag is temporarily absent.

---

## 2. Feature Selection & Target Band Decisions

### D5. Strictly 10 Upstream `X` Inputs — Excluding All Finished-Butter Outputs (Zero Data Leakage)
- **Decision:** Restrict the Moisture Predictor's input vector strictly to **10 upstream/live parameters**:
  1. `inlet_temp_c`
  2. `cream_flow_kg_hr`
  3. `churn_rpm`
  4. `work1_rpm`
  5. `vacuum_bar`
  6. `bm_circ_temp_c`
  7. `wash_water_temp_c`
  8. `pump_pct_clean` (`moisture_pump_pct`)
  9. `scada_chilled_supply_c` (`TT8317.101`)
  10. `crt_fat_pct`
  *(plus `is_line1` and `is_tb` mode flags)*.
  Explicitly **exclude** `butter_temp_c` (Butter Exit Temp), `salt_pct`, `color`, and `packing_temp`.
- **Alternatives Considered:** Include `butter_temp_c` and `salt_pct` as predictors (which slightly improves statistical correlation).
- **Why We Did This:** `butter_temp_c`, `salt_pct`, and `color` are **downstream finished-butter outputs (`Y`)** measured *at or after* the butter exits the churner (and `salt_pct`/`color` require lab testing). Using them to predict moisture is **data leakage** and breaks live plant deployment where the operator needs a real-time moisture estimate *before* lab results return.
- **Consequence:** 100% causally valid, zero-LIMS-dependency soft sensor that maps directly to live PLC/SCADA tags.

### D6. Engineering 3 Derived Physics Ratios (`rpm_per_flow`, `work_agitation`, `effective_dosing`)
- **Decision:** Compute 3 domain-physics ratios automatically from the 10 dials (in both Python training and JS/backend inference):
  - `rpm_per_flow = churn_rpm / max(500, cream_flow_kg_hr)`
  - `work_agitation = (work1_rpm * churn_rpm) / 50000.0`
  - `effective_dosing = pump_pct * (work1_rpm / 41.0)` for TB; `(work1_rpm - 43.0) * 1.5` for WB.
- **Alternatives Considered:** Feed only the 10 raw numbers to the models.
- **Why We Did This:** Axis-aligned decision trees struggle to learn diagonal ratios like `RPM ÷ Flow`. Physically, running `1,200 RPM` at `5,000 kg/hr` is gentle (`0.24 RPM/kg/hr`), whereas `1,200 RPM` at `2,500 kg/hr` is severe over-beating (`0.48 RPM/kg/hr`) that heats butter, strips fat into buttermilk, and alters water retention. In fact, `rpm_per_flow` proved to be the **#1 physical driver** across the entire dataset (`+0.51` correlation with exit temp, `-0.48` with production rate, `+0.20` with buttermilk fat loss).
- **Consequence:** Better tree splits and cleaner physical response without adding a single extra sensor.

### D7. Unifying the Golden Moisture Target Band at `15.81% – 15.92%` (Cap `16.00%`)
- **Decision:** Set the Golden Moisture target band to **`15.81% – 15.92%`** (sweet-spot aim `15.86%`; `15.92% – 16.00%` caution buffer; `> 16.00%` FSSAI legal breach; `< 15.81%` dry / milkfat giveaway).
- **Alternatives Considered:** Earlier POC drafts used `15.85% – 15.95%` (aim `15.90%`).
- **Why We Did This:** Auditing all 201 batches revealed a **target paradox**: across 4 months, batch-wise moisture has `mean = 15.776%`, `σ = 0.047%`, `p90 = 15.828%`, and even the #1 Golden Batch (`BBF3201L1`) averaged `15.844%` with hourly wobble `σ = ±0.081%`. Aiming at `15.90% – 15.95%` with `±0.08%` natural shift wobble puts the plant at constant risk of breaching the `16.00%` FSSAI legal ceiling — AND caused entering the Golden Batch parameters into the predictor to falsely flag `"Too Dry (<15.85%)"`.
- **Consequence:** Complete alignment between Golden Batch Optimizer and Moisture Predictor — entering Golden Green Zone settings lands cleanly inside `15.81% – 15.92%` while preserving a `0.08% – 0.14%` legal safety buffer.

### D8. Two-Sided Moisture Control Instead of One-Sided Maximization
- **Decision:** Design both the KPI messaging and the Control Advisor as **strictly two-sided**: lift moisture when `< 15.81%` (stop giving away expensive butterfat), and actively pull moisture down when `> 15.92%` or `> 16.00%` (prevent illegal FSSAI breaches and rework).
- **Alternatives Considered:** Treat higher moisture as universally better.
- **Why We Did This:** In butter manufacturing, moisture is a **two-sided cliff**: below target bleeds profit silently (`₹520/kg` milkfat packed instead of water), while crossing `16.00%` violates FSSAI food law and forces expensive batch rework.
- **Consequence:** Operators get clear directional guidance (`Increase` vs `Decrease`) in both failure modes.

### D9. Selecting All 6 Target Factors & Uniform Batch-Wise Bell Curves
- **Decision:** Track **6 target factors** on a uniform batch-count Y-axis (`n = 201` batches) with fitted Gaussian bell curves: `Moisture %`, `Salt %`, `Butter Color`, `Butter Exit Temp`, `Buttermilk Fat Loss`, and `Production Rate`.
- **Alternatives Considered:** Track only the 4 lab/packing specs (`Moisture`, `Salt`, `Color`, `Exit Temp`).
- **Why We Did This:** `Buttermilk Fat Loss` (`45.1 tonnes` of butterfat lost in just 4 months — worth more than half of the `₹0.96 Cr/yr` savings!) and `Production Rate` (`t/hr`, directly controlling specific power `kWh/t` and exit temperature) are the two biggest operational/financial levers outside finished-butter moisture. Using the exact same Y-axis unit (`number of batches`) across all 6 charts eliminates visual distortion when comparing distributions.
- **Consequence:** Gives plant management a single-glance view of quality, yield, and throughput simultaneously.

---

## 3. Machine Learning, Training & Amplification Decisions

### D10. Date-Grouped 5-Fold Cross-Validation (No Random Row Shuffling)
- **Decision:** Group cross-validation folds strictly by **calendar date** (`fold_of = {date: i % 5}`) so every hour of a given shift/day is either entirely in train or entirely in validation.
- **Alternatives Considered:** Standard random K-fold split across hourly rows.
- **Why We Did This:** Consecutive hours within the same shift share identical cream tanks, ambient conditions, and operator settings. Random row-level splitting leaks adjacent hours from the same shift into both train and test, artificially inflating $R^2$ and hiding real generalization error.
- **Consequence:** Honest unseen-day generalization benchmark (`±0.088%` CV MAE).

### D11. Explaining Low Moisture CV $R^2$ (`~3%`) vs High Exit Temp CV $R^2$ (`39.4%`)
- **Decision:** Report honest unweighted CV $R^2$ alongside MAE (`±0.088%`) and `Within ±0.10%` (`57.4%`), rather than hiding low $R^2$.
- **Why This Happens (Closed-Loop Confounding):** Operators actively adjust the moisture/brine pump every hour to keep moisture pinned tightly around `15.8%` (`σ ≈ 0.10%` across the entire plant). When a human/PID loop actively cancels out variation, total variance (`SS_tot`) collapses toward lab measurement noise — so even a very tight `±0.088%` error produces a small $R^2$. Butter Exit Temp is *not* closed-loop regulated the same way, so its physical signal shines through (`39.4%` CV $R^2$, `±0.44 °C` MAE).
- **Consequence:** Technically defensible metrics that won't collapse under data-science scrutiny.

### D12. Keeping All 4 Algorithms (`RF`, `GBT`, `Ridge`, `CART`) in Pure NumPy + JSON
- **Decision:** Implement all 4 models in **pure NumPy** (`src/ml_models.py`) and serialize them to plain **JSON** (`models/moisture_predictor_100pct_data.json`) instead of `scikit-learn` + `pickle`.
- **Alternatives Considered:** Train a single `scikit-learn` or `XGBoost` model and save as `.pkl`.
- **Why We Did This:**
  1. **Why 4 algorithms:** Random Forest is the default today (best CV MAE + captures non-linear breach interactions that linear Ridge misses), but keeping all 4 runnable in the same benchmark lets the pipeline automatically re-rank models via Champion-Challenger as 12+ months of seasonal data accumulate.
  2. **Why Pure NumPy + JSON:** Zero `pickle` security risks, zero Python/sklearn version lock-in, retrains in `10–45 seconds` with only `numpy` and `pandas`, and the exported JSON trees run natively in **Python, JavaScript/Browser, Node.js, Go, Java, or C#** in `< 5 ms`.
- **Consequence:** Drop-in portability into any existing OG plant dashboard backend.

### D13. Removing the `18×` Synthetic Anomaly Duplicate Rows (Training on 100% Real Data)
- **Decision:** Remove the earlier `weights[y > 15.92] = 18` (`np.repeat`) synthetic row duplication completely and train all 4 models on **100% of clean real plant rows (`n = 2,578`, zero duplicate rows)** with finer tree leaves (`min_samples_leaf = 4–6`, `max_depth = 7–9`).
- **Alternatives Considered:** Keep `18×` upsampling of `>15.92%` rows so shallow trees react strongly to breaches.
- **Why We Did This:** Artificial `18×` duplication distorts the true plant data distribution and is hard to defend in an engineering audit. By removing all synthetic duplication and allowing finer leaf granularity (`min_samples_leaf = 4–5`), the trees naturally isolate real breach regimes (like `5 Sep` at `Pump = 42%, Work-1 = 45, Flow = 5,069`) purely from real historical records.
- **Consequence:** 100% genuine plant training data (`2,578` rows, zero fake copies) while still flagging `>16.00%` breaches naturally.

### D14. Adding Per-Model Deviation Amplification Factors ($\alpha$) — and Documenting the Trade-off
- **Decision:** Apply post-prediction deviation amplification across all 4 models:
  $$\hat{y}_{\text{amp}}(x) = \mu_y + \alpha_m \cdot \big(\hat{y}_{\text{raw}}(x) - \mu_{\hat{y}, m}\big)$$
  with calibrated factors: **Random Forest `1.99×`**, **Gradient Boosting `2.22×`**, **Ridge `2.25×`**, **CART `1.71×`** (computed via `min(max(ols_alpha, 1 + 0.55*(std_y/std_p - 1)), 2.25)`), stored in `live_models.amp` as an adjustable scalar.
- **Alternatives Considered:** Leave raw unamplified tree averages (`α = 1.0×`).
- **Why We Did This:** Tree ensembles average dozens of trees, causing **variance shrinkage** toward the `15.78%` plant mean — so even when actual moisture dropped to `15.60%` (e.g., `16 Nov` ~20:30) or spiked to `16.50%` (`5 Sep`), raw predictions stayed muted (`15.75%` and `16.09%`). Applying $\alpha$ restores realistic excursion sensitivity: RF full-data MAE drops `±0.0694% → ±0.0581%`, $R^2$ rises `39.4% → 52.2%`, and `5 Sep` shift MAE drops in half (`±0.105% → ±0.049%`).
- **Honest Trade-Off & Production Guidance:** On *brand-new unseen hours*, $\alpha$ amplifies both signal and random prediction noise. Therefore, `alpha` is kept as an **editable post-prediction scalar** (not baked into the tree leaves): stakeholders can inspect the calibrated `1.99×` historical fit, while live plant deployment can conservatively dial `alpha` to **`1.3× – 1.5×`** to balance early breach sensitivity against false-alarm rate without retraining.

### D15. Showing All 4 Shift Replays Simultaneously on 100%-Trained Models
- **Decision:** Display all 4 key shifts (`16 Nov #1 Golden 23h`, `5 Sep 16.50% Breach`, `11 Nov 16.07% Breach`, `5 Nov Normal Shift`) together in a 2×2 grid using the **100%-data-trained models** (not an 80/20 split), with a live `Amp (α)` control and explicit labeling distinguishing 100% historical fit from 5-fold CV generalization error.
- **Why We Did This:** Production models deployed to a factory are always trained on **100% of available clean history** (never discarding the most recent 20% of seasonal data). Displaying all 4 shifts simultaneously lets reviewers visually verify normal, golden, and breach behavior at a glance while Tab 4 transparently preserves unseen 5-fold CV reference metrics.

---

## 4. Two-Sided Control Advisor & Golden Batch Decisions

### D16. Greedy Multi-Step Coordinate Search + Coupled Golden Anchor Fallback (`computeControlPlan`)
- **Decision:** Instead of hard-coded `if/else` rules, the Control Advisor runs a **live multi-step coordinate search** (up to 5 controllable dials) directly against the active ML model inside safe mechanical bounds (`SAFE` limits), with a fallback testing 3 coupled Golden operating anchors when 1-dial-at-a-time search hits a coupled tree split (e.g., Line 2 low-flow + low-pump runs).
- **Alternatives Considered:** Static text tips (`"Increase pump"` without numbers) or single-dial lookup.
- **Why We Did This:** Tree models split on interactions (`flow` + `pump` together). Changing only `pump` while `flow` stays at `2,493 kg/hr` can leave the tree stuck in a dry leaf. Testing coupled anchors guarantees that clicking **Apply Recommended Settings** reliably lands the prediction inside `15.81% – 15.92%` across both dry and `>16%` breach regimes without ever recommending unsafe machine extremes.
- **Consequence:** Deterministic, `< 5 ms`, model-consistent operator setpoints.

### D17. Composite `0–100` Golden Batch Score Formula
- **Decision:** Score each batch (`≥ 5` hrs) on a `0–100` scale combining moisture accuracy to target (penalizing both dry giveaway and `>16.0%` breaches), hourly moisture stability ($\sigma$), cool/firm butter exit temperature (`12.4–13.3 °C`), low buttermilk fat loss (`≤ 0.70%`), and steady throughput.
- **Why We Did This:** A batch that hits `15.85%` moisture while running soft `15.0 °C` butter or dumping `0.95%` fat into buttermilk is *not* a Golden Batch. The composite score ensures only batches that win across **quality, compliance, yield, and thermal stability** rank in the Top 5.

### D18. Conservative `₹0.96 Cr/yr` ROI Calculation
- **Decision:** Quantify annual recoverable value strictly from **Butter Plant 3's own already-achieved Golden median** (`4,712.5 t` in 4 months → `14,099 t/yr` annualized):
  1. Moisture tightening (`15.78% → 15.84%`): **`8.3 t/yr`** butterfat saved.
  2. Buttermilk fat loss reduction (`0.751% → 0.695%`): **`10.1 t/yr`** butterfat saved.
  3. Total: **`18.4 t/yr` × `₹520/kg` = `₹0.96 Cr/yr`**.
- **Why We Did This:** Using theoretical maximums (e.g., `15.98%` moisture or `0.40%` buttermilk fat) loses credibility with dairy plant managers. Benchmarking the plant strictly against its **own proven historical Golden Batches** makes the `₹0.96 Cr/yr` target realistic and immediately defensible.

---

## 5. Dashboard UX & Factory OT/IT Deployment Decisions

### D19. Clean Light-Mode-Only Reference Dashboards with Baked-In Offline CSS & Direct Numeric Inputs
- **Decision:** Remove dark mode, loud colored readout boxes, and meta-text banners; bake standalone fallback CSS directly into both HTML files; pair every dial slider with a direct `<input type="number">` box.
- **Why We Did This:** Earlier HTML exports broke styling when opened offline outside the IDE preview pane because external CDN Tailwind scripts were unreachable. Operators and reviewers also need to type exact values (e.g. `4758`, `1055`, `37.7`) rather than fighting slider increments.

### D20. Strictly Read-Only Purdue L3.5 Dual-NIC Fanless Edge IPC (No GPU, No PLC Write)
- **Decision:** Deploy onto a fanless x86 Industrial PC (`Advantech ARK-1221L` / `UNO-148` or `Siemens IPC227G`) with two physically separated GbE NICs (`eth0` OT read-only VLAN, `eth1` IT/display VLAN, `ip_forward = 0`) and local TimescaleDB NVMe buffer — **zero write access** to any PLC/VFD and **no GPU**.
- **Why We Did This:** Tabular tree ensembles run in `< 5 ms` on a standard industrial x86 CPU (making GPUs unnecessary single points of failure), and dairy OT teams will not approve any third-party system that can write to live CBMM PLCs or bridge OT/IT networks.

### D21. Software Soft-Sensor First (`₹1.8–4.7 Lakhs`) Before Optional Phase 2 Inline NIR (`₹25–60 Lakhs/line`)
- **Decision:** Deploy the 10-tag software soft-sensor first (zero pipe cutting, zero shutdown, payback in `< 3 weeks` against `₹0.96 Cr/yr` savings), positioning sanitary inline NIR probes (e.g. FOSS ProFoss 2 Butter) strictly as an optional Phase 2 upgrade if automated closed-loop PLC dosing is desired later.
- **Why We Did This:** Maximizes immediate ROI with near-zero operational disruption and builds real plant trust before any major CapEx hardware commitment.
