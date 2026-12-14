# Modeling & Two-Sided Control Architecture

> **Purpose:** Complete technical documentation of the feature vector, 4-algorithm pure-NumPy ML suite, validation methodology, variance amplification ($\alpha$), Two-Sided Control Advisor (`computeControlPlan`), Golden Batch scoring, and Champion-Challenger retraining workflow.

---

## 1. Input Features (`X`) & Zero-Leakage Contract

The Moisture Predictor uses **15 numerical features** derived strictly from **10 upstream/live inputs + 2 mode flags** (zero finished-butter outputs like `butter_temp_c`, `salt_pct`, or `color`):

| Index | Feature Name | Source / Formula | Controllable? |
|---|---|---|---|
| `0` | `is_line1` | `1.0` if Line 1 else `0.0` (Line 2) | Mode flag |
| `1` | `is_tb` | `1.0` if Table Butter else `0.0` (White Butter) | Mode flag |
| `2` | `inlet_temp_c` | Cream Inlet Temp (`°C`) | Yes |
| `3` | `cream_flow_kg_hr` | `max(500.0, cream_flow_kg_hr)` (`kg/hr`) | Yes |
| `4` | `churn_rpm` | Churning Cylinder Speed (`RPM`) | Yes |
| `5` | `work1_rpm` | Working-1 Auger Speed (`RPM`) | Yes |
| `6` | `vacuum_bar` | Vacuum Chamber Pressure (`bar`) | Yes |
| `7` | `bm_circ_temp_c` | Buttermilk Circulation Temp (`°C`) | Yes |
| `8` | `wash_water_temp_c` | Wash Water Temp (`°C`) | Yes |
| `9` | `pump_pct_clean` | `moisture_pump_pct` if `is_tb == 1` else `0.0` (`%`) | Yes (TB only) |
| `10` | `scada_chilled_supply_c` | MIS SCADA `TT8317.101` (`°C`, fallback `3.10`) | Observed utility |
| `11` | `crt_fat_pct` | CRT Tank Fat % (`%`, fallback `38.5`) | Observed tank spec |
| `12` | `rpm_per_flow` | `churn_rpm / max(500.0, cream_flow_kg_hr)` | Derived physics |
| `13` | `work_agitation` | `(work1_rpm * churn_rpm) / 50000.0` | Derived physics |
| `14` | `effective_dosing` | `pump * (work1_rpm / 41.0)` if TB else `(work1_rpm - 43.0) * 1.5` | Derived physics |

---

## 2. Four-Algorithm Pure-NumPy Suite (`src/ml_models.py`)

All 4 algorithms are implemented in pure NumPy (zero `scikit-learn`/`pickle` dependency), trained on **100% of clean plant data (`n = 2,578` rows, zero synthetic or `18×` duplicate rows)**, and serialized to `models/moisture_predictor_100pct_data.json`:

| Algorithm | Key Hyperparameters | Why Included |
|---|---|---|
| **Random Forest (`rf`)** *(Default)* | `n_estimators=45`, `max_depth=9`, `min_samples_leaf=4`, `max_features_frac=0.7` | Best overall MAE & $R^2$; captures non-linear breach interactions cleanly without overfitting a single split. |
| **Gradient Boosted Trees (`gbt`)** | `n_estimators=75`, `lr=0.075`, `max_depth=4`, `min_samples_leaf=5`, `subsample=0.85`, `l2_leaf=1.5` | Strong challenger; sharp sensitivity to high-moisture excursions (`5 Sep` breach). |
| **Decision Tree (`cart`)** | `max_depth=7`, `min_samples_leaf=6` | Fully interpretable single-tree baseline for auditability. |
| **Ridge Regression (`ridge`)** | `alpha=15.0` (L2 regularized linear model with z-score scaling) | Linear sanity baseline; explicitly demonstrates *why* non-linear tree ensembles are required (linear models miss the non-linear `5 Sep` breach jump). |

---

## 3. Deviation Amplification ($\alpha$) & Honest Accuracy Trade-Off

### Why Amplification Was Added
Averaging 45–75 trees causes **variance shrinkage** toward the plant mean (`15.777%`): raw predictions move in the right direction during dry dips (`15.60%`) and wet breaches (`16.50%`), but their amplitude is compressed.

We apply a clean, reversible post-prediction linear stretch stored in `live_models.amp`:
$$\hat{y}_{\text{amp}}(x) = \mu_y + \alpha_m \cdot \big(\hat{y}_{\text{raw}}(x) - \mu_{\hat{y}, m}\big)$$
where:
$$\alpha_m = \min\!\left(\max\!\left(\frac{\text{Cov}(y, \hat{y}_m)}{\text{Var}(\hat{y}_m)},\; 1 + 0.55 \cdot \left(\frac{\sigma_y}{\sigma_{\hat{y}, m}} - 1\right)\right),\; 2.25\right)$$

### Measured Performance Across All 4 Models (`n = 2,578` Clean Hours)

| Algorithm | Amplification ($\alpha$) | Raw 100% MAE | Amplified 100% MAE | Amplified 100% $R^2$ | Strict Unseen 5-Fold CV MAE |
|---|---|---|---|---|---|
| **Random Forest** *(Default)* | `1.99×` | `±0.0694%` | **`±0.0581%`** | **`52.2%`** | `~±0.088%` |
| **Gradient Boosted Trees** | `2.22×` | `±0.0770%` | **`±0.0697%`** | **`33.1%`** | `~±0.089%` |
| **Decision Tree (CART)** | `1.71×` | `±0.0793%` | `±0.0817%` | `9.4%` | `~±0.090%` |
| **Ridge Regression** | `2.25×` | `±0.0884%` | `±0.0884%` | `-1.5%` | `~±0.089%` |

### Shift Replay Performance (Random Forest, $\alpha = 1.99\times$, 100%-Trained Data)
- **`16 Nov · Line 1 TB (#1 Golden 23h, BBF3201L1)`:** MAE **`±0.055%`** (tracks the ~20:30 `15.60%` dip and `15.96%` peak)
- **`5 Sep · Line 1 TB (16.50% Breach, BBF2481L1)`:** MAE **`±0.049%`** (down from `±0.105%`; climbs to `16.41%` on the real breach)
- **`11 Nov · Line 2 WB (16.07% Breach, BBF3151L2)`:** MAE **`±0.084%`** (down from `±0.105%`)
- **`5 Nov · Line 1 TB (Normal Shift, BBF3091L1)`:** MAE **`±0.067%`** (down from `±0.071%`)

> [!IMPORTANT]
> **In-Sample Fit vs. Live Unseen Generalization:** The `±0.0581%` MAE and `52.2%` $R^2$ reflect **100% historical fit** (models evaluated on shifts they were trained on). True **unseen future-day accuracy** remains `~±0.088% – ±0.095%` (5-fold date-grouped CV). On live unseen factory telemetry, high $\alpha$ (`≥2.0×`) amplifies both signal and sensor noise — so production backends should treat `alpha` as a configurable scalar (recommended **`1.3× – 1.5×`** for conservative live alerting).

---

## 4. Two-Sided Control Advisor (`computeControlPlan`)

Target band: **`LOW = 15.81%`**, **`AIM = 15.86%`**, **`HIGH = 15.92%`**, **`LEGAL_LIMIT = 16.00%`**.

1. **Status Classification:**
   - `< 15.81%` → `BELOW_TARGET` (`dir = +1`, lift moisture to stop milkfat giveaway)
   - `15.81% – 15.92%` → `ON_TARGET` (`dir = 0`, hold steady; flag any controllable dial outside its Green Zone as an informational note)
   - `15.92% – 16.00%` → `HIGH_BUFFER` (`dir = -1`, trim slightly to restore safety margin)
   - `> 16.00%` → `BREACH_RISK` (`dir = -1`, urgent reduction below `15.92%`)
2. **Bounded Mechanical Search Space (`SAFE` Limits):**
   Never recommends unsafe extremes: `pump_pct_clean ∈ [24.0, 39.5]`, `work1_rpm ∈ [37, 44]`, `cream_flow_kg_hr ∈ [3600, 4950]`, `churn_rpm ∈ [1000, 1320]`, `inlet_temp_c ∈ [8.0, 9.6]`, `wash_water_temp_c ∈ [2.8, 3.6]`, `bm_circ_temp_c ∈ [2.2, 3.5]`, `vacuum_bar ∈ [0.17, 0.94]`. Non-controllable inputs (`scada_chilled_supply_c`, `crt_fat_pct`, `is_line1`, `is_tb`) are **never** modified.
3. **Optimization Algorithm:**
   - Runs up to **5 greedy coordinate-descent steps** across controllable dials, scoring each candidate by `(|pred - 15.86| - |pNew - 15.86|) - 0.003 * moveFrac` while forbidding overshoot past `HIGH` (when lifting) or `LOW` (when reducing).
   - **Coupled Anchor Fallback:** If 1-dial greedy search gets stuck on a coupled tree split (e.g., Line 2 low-flow + low-pump), tests 3 proven Golden operating anchors (preserving observed utility/tank inputs) + 3 greedy refinement steps, picking the minimum-distance solution inside `[15.81%, 15.92%]`.

---

## 5. Multi-Task Benchmark & Golden Batch Analytics (`src/run_golden_batch_analysis.py`)

Across all 4 plant modeling tasks (5-fold date-grouped CV):
- **Hourly Butter Exit Temp (`n = 2,648`):** Random Forest wins at **`±0.44 °C` MAE**, **`39.4%` CV $R^2$**.
- **Batch Composite Golden Score (`n = 201`):** Random Forest wins at **`±5.93 pts` MAE**, **`25.3%` CV $R^2$**.
- **Hourly Moisture % (`n = 1,653` TB / `2,578` all):** Random Forest wins at **`±0.088%` MAE** (closed-loop confounded CV $R^2$ `~3–4%`).
- **Daily Buttermilk Fat Loss (`n = 112`):** Gradient Boosted Trees / Ridge (`±0.076–0.077%` MAE).

**Top Physical Drivers (Spearman Rank Correlations):**
- **`rpm_per_flow` (Agitation per kg):** `#1` lever — Exit Temp `▲ 0.51`, Production Rate `▼ 0.48`, Buttermilk Fat Loss `▲ 0.20`, Moisture `▼ 0.12`.
- **`cream_flow_kg_hr`:** Higher steady flow cools butter and raises `t/hr`, cutting `kWh/t`.
- **`moisture_pump_pct` & `work1_rpm`:** Primary two-sided moisture levers.
